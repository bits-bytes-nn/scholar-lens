# Scholar-Lens 설계 문서

> Maintainer design notes, in Korean. The English overview is [architecture.md](./architecture.md); setup is in [getting-started.md](./getting-started.md).

현재 코드의 동작을 설명하는 기술 참조 문서입니다. 설치는 [README](../README.ko.md), CLI 옵션 전체는 [usage.md](./usage.md), 글쓰기 원칙은 [writing-principles.md](./writing-principles.md)에 있고, 이 문서는 그 뒤에서 무엇이 어떻게 돌아가는지를 다룹니다. 코드 위치는 `파일::심볼` 형식으로 적습니다.

## 목차

1. [개요와 데이터 흐름](#1-개요와-데이터-흐름)
2. [CLI와 작업 계약](#2-cli와-작업-계약)
3. [리뷰 워크플로](#3-리뷰-워크플로)
4. [요약, 기술 가이드, 논문 서베이 파이프라인](#4-요약-기술-가이드-논문-서베이-파이프라인)
5. [데이터 수집과 파싱](#5-데이터-수집과-파싱)
6. [블로그 규칙과 검증](#6-블로그-규칙과-검증)
7. [발행](#7-발행)
8. [LLM 런타임](#8-llm-런타임)
9. [설정 참조](#9-설정-참조)
10. [인프라](#10-인프라)
11. [관측성](#11-관측성)
12. [테스트와 CI](#12-테스트와-ci)
13. [확장 지점](#13-확장-지점)

## 1. 개요와 데이터 흐름

Scholar-Lens는 네 종류의 글(리뷰, 요약, 기술 가이드, 논문 서베이)을 만듭니다. 서베이는 계획과 쓰기 두 단계입니다(4.3절).

| 종류 | `kind` | 입력 | 파이프라인 |
| --- | --- | --- | --- |
| 논문 리뷰 | `review` | arXiv ID 또는 PDF URL, 선택적 코드 저장소 | `application/use_cases/paper.py::run_paper` → `sections_engine/explainer.py::PaperReviewer`(3장) |
| 논문 요약 | `summarize` | arXiv ID 또는 PDF URL | `application/use_cases/paper.py::run_paper` → `sections_engine/summarizer.py::PaperSummarizer`(4.1절) |
| 기술 가이드 | `guide` | 문서 URL 목록, 참고 자료 URL(`--reference`), 선택적 검색어 | `application/use_cases/guide.py::run_guide` → `application/use_cases/guide.py::write_guide_with_evidence` |
| 논문 서베이 계획 | `survey_plan` | 주제, 필수 논문(`--paper`), 연도 범위 | `application/use_cases/survey_plan.py::run_survey_plan` → 계획 파일(JSON, 글 아님) |
| 논문 서베이 | `survey_write` | 계획 파일(로컬 경로 또는 `s3://`) | `application/use_cases/survey_write.py::run_survey_write` → `write_survey_with_evidence` |

모든 실행은 같은 경로를 탑니다.

```
CLI (로컬)  ─┐
             ├─ JobRequest ─ entrypoints/runtime.py::run_job
Batch worker ┘        │
                      ├─ bootstrap.py::run_use_case   설정으로 어댑터를 만들고 유스케이스에 넘김
                      │     └─ application/use_cases/<명령>.py   (수집 → 생성 → 포맷, 포트만 사용)
                      ├─ application/run.py::publish_artifact
                      │     └─ adapters/github/publisher.py::Publisher
                      │           정규화 → 이미지 로컬화 → 규칙 검증 → 저장 → S3 → PR(GitHub API)
                      └─ 지표 · SNS 알림 · 결과 매니페스트(S3)
```

### 1.1 계층

계층의 정본은 `pyproject.toml`의 import-linter 계약(`[tool.importlinter]`)이고, CI가 `lint-imports`로 확인합니다. 의존은 아래 방향으로만 흐릅니다.

```
entrypoints (cli.py, entrypoints/, bootstrap.py)   인자 해석, Batch 워커, 실행 수명주기, 설정 로드, 의존성 조립
      │                    └──────────────┐
      ▼                                   ▼
application (use_cases/, run.py, 엔진, ports.py)   sections_engine/ (sections 엔진, bootstrap만 import)
      │                                   │
      ▼                                   ▼
adapters (agentcore, aws, bedrock, code, documents, github, http, packages, scholarly, web)
      │       어댑터는 domain과 application.ports만 import
      ▼
domain (순수 코드: 모델, 규칙, 검증, Markdown, 프롬프트 본문)
```

- `domain`은 다른 계층과 SDK를 import하지 않습니다.
- `application`은 `domain`만 import합니다. 유스케이스는 어댑터를 인자(`*Tools` 포트)로 받습니다.
- `adapters`와 `sections_engine`은 다른 계층 중 `domain`과 `application.ports`(`sections_engine`은 어댑터도)만 import합니다. 어댑터끼리는 서로 import할 수 있습니다(재시도, HTTP, 세션 같은 공용 기반과 웹 수집).
- `sections_engine`을 import하는 곳은 `bootstrap.py`뿐입니다. 유스케이스는 이 엔진을 `SectionsWriter` 포트로만 부릅니다.
- `scholar_lens.configs`는 엔트리포인트와 `bootstrap.py`만 읽습니다. 다른 계층은 설정 값을 생성자 인자나 `application.ports.RunSettings`(구조적 타입)로 받습니다.
- 외부 SDK(boto3, botocore, httpx, requests, strands, LangChain, PyGithub)는 `adapters`와 `sections_engine`만 직접 import합니다.

### 1.2 모듈

| 경로 | 역할 |
| --- | --- |
| `scholar_lens/cli.py`, `__main__.py` | CLI 진입점(`python -m scholar_lens`, 콘솔 스크립트 `scholar-lens`), 인자 해석, Batch 워커(`worker`) |
| `entrypoints/runtime.py` | 비밀값 로드, `run_job`, 결과 기록, SNS 알림 형식, 결과 매니페스트, `publish` 실행(`run_publish`) |
| `entrypoints/logs.py` | 콘솔·로그 파일 로깅 설정(프로세스마다 한 번) |
| `bootstrap.py` | 조립 지점: `Config`로 실행 문맥(`AwsRunContext`)과 명령별 어댑터 묶음(`GuideToolkit`, `PaperToolkit`, `SurveyPlanToolkit`, `SurveyWriteToolkit`)을 만들고 `run_use_case`가 작업을 유스케이스에 넘김. 상태·비용 명령의 어댑터(`job_queue`, `cost_sources`) |
| `configs/config.py` | 설정 모델과 `config.yaml` 로드 |
| `application/ports.py` | 포트: `LanguageModel`, `EvidenceModels`, `TextStore`(별칭 `CheckpointStore`), `ObjectStore`, `BlogSource`, `PostPublisher`, `PackageIndex`, `WebResearch`, `GuideResearch`, `PaperOrigin`, `SectionsWriter`, `SurveyPlanning`, `CandidateSearch`, `PlanIndex`, `ReferenceReader`, `SurveyFinalizer`, `JobQueue`, `RunLedger`, `BilledCosts`, 명령별 `*Tools`, 설정 보기(`RunSettings`) |
| `application/run.py` | 실행 문맥(`RunContext`: 설정, 블로그, 발행기, 버킷), 결과(`PipelineOutcome`), 공통 발행 단계(`publish_artifact`, `find_published_post`, `refresh_conventions`, 번역 지침 로드, 글 종류 검사) |
| `application/use_cases/paper.py`, `guide.py`, `survey_plan.py`, `survey_write.py`, `publish.py`, `status.py`, `costs.py` | 명령 하나에 유스케이스 하나: 리뷰·요약, 기술 가이드, 서베이 계획·쓰기, 저장된 글 발행, 원격 작업 상태, 비용 보고 |
| `application/post_engine.py`, `evidence_writer.py`, `guide_engine.py`, `survey_engine.py`, `checkpoints.py` | 근거 장부 엔진(가이드·서베이): 공통 흐름, 읽기·집필·검증·수정, 종류별 훅, 단계 저장점과 재개 |
| `domain/` | 순수 코드: 근거·개요·명세(`specs/`), 검증기, 편집 트랜잭션, 삭제가 남긴 고아(`orphans.py`), 글을 인용하는 PR 메모(`quoted_notes.py`), Markdown(`markdown/`), 블로그 규칙(`conventions.py`, `validation.py`), 글 조립(`post_format.py`), 발행 요청(`publishing.py`), 작업 계약(`jobs.py`), 논문·가이드·서베이 모델(`paper/`, `guide/`, `survey/`), 수집 자료(`research.py`, `sources.py`), 모델 목록·가격(`model_registry.py`), 상수(`constants.py`), 프롬프트 본문과 공용 규칙(`prompts/`), 프롬프트 펜스 무력화(`prompt_safety.py`), 호출 단계 문맥(`usage_context.py`) |
| `adapters/aws/` | S3·SSM(`storage.py`), Batch 제출·조회와 결과 매니페스트(`batch.py`), CloudWatch 지표(`metrics.py`), SNS(`notifications.py`), 세션(`session.py`), 실행 기록·Cost Explorer, 실행 환경 판정 |
| `adapters/bedrock/` | Strands 모델(`strands_models.py`), 역할별 모델(`role_models.py`), LangChain 모델 팩토리(`chat_models.py`), 프롬프트 템플릿(`prompts/`), 출력 파서, 토큰 집계(`usage.py`), 서베이 호출(`survey_calls.py`) |
| `adapters/documents/` | 논문 파싱(`parser.py`), 논문 읽기 조립(`paper_reader.py`), 속성·인용 추출(`content_extractor.py`), HTML→Markdown(`html.py`), 그림 검사·SVG 래스터화(`images.py`) |
| `adapters/scholarly/` | arXiv, PDF, 논문 소스(`paper_source.py`), 서지 색인(`index.py`, `metadata.py`), 서베이 후보 단계(`candidates.py`), 계획 논문 색인(`plan_index.py`), 서베이 논문 원문과 근거 캐시(`survey_documents.py`) |
| `adapters/web/` | 웹 조사(`research.py`), 수집 자료 저장본(`snapshot.py`), 가이드 자료 수집·분류(`guide_research.py`) |
| `adapters/github/` | 발행기(`publisher.py`), 블로그 브랜치·PR 동기화(`blog_sync.py`), 블로그 규칙·글 조회(`conventions.py`) |
| `adapters/agentcore/` | AgentCore Code Interpreter 샌드박스(`code_interpreter.py`), AgentCore Web Search(`web_search.py`) |
| `adapters/code/`, `adapters/packages/`, `adapters/http/`, `adapters/retry.py` | 저장소 복제와 코드 요약, PyPI, SSRF 방지·IP 고정 전송·속도 제한, 재시도 정책 |
| `adapters/files.py`, `adapters/conventions_file.py`, `adapters/checkpoint_version.py` | 로컬 경로와 실행 버킷의 `s3://` 경로 입출력(`Files` 포트), 기준 명세(`assets/post_conventions.yml`) 읽기, 단계 중간 저장점을 만든 코드의 해시 |
| `sections_engine/` | sections 엔진(리뷰·요약을 쓰는 유일한 엔진, `SectionsWriter` 포트 뒤, 4.4절): 리뷰(`explainer.py`), 요약(`summarizer.py`), 표적 수정 검사(`section_loop.py`), 인용 요약, 메모리 안 코드 색인(`code_index.py`, `InMemoryVectorStore`), 임베딩, 배치 처리, 프롬프트, 포트 구현(`writers.py`) |
| `scripts/` | CDK 스택(`deploy_infra.py`), CI synth 검사, 비밀값 기록, 블로그 규칙 불일치 검사, 배포 리비전 확인(`deployed_revision.py`), CI와 같은 검사 묶음(`check.sh`) |

## 2. CLI와 작업 계약

### 2.1 명령

`cli.py::build_parser`가 하위 명령 아홉 개를 정의합니다(`survey`는 `plan`·`write` 두 단계).

| 명령 | 동작 |
| --- | --- |
| `review SOURCE`, `summarize SOURCE` | 논문 산출물을 로컬에서 실행하거나 `--remote`로 제출. `--max-cost-usd`는 그 실행의 비용 상한을 덮어씀(`entrypoints/runtime.py::with_overrides`; `guide`, `survey write`도 받음. 리뷰·요약에서는 토큰 상한을 풀어 요청한 비용이 상한이 됨. 유한한 양수만 받음) |
| `guide [URL...] [--reference URL]...` | 기술 가이드를 로컬에서 실행하거나 `--remote`로 제출(문서 URL과 참고 자료 URL 중 하나 이상) |
| `survey plan TOPIC [--paper ID]... [--reference URL]... [--since Y] [--until Y]` | 서베이 계획 파일을 만들거나 `--remote`로 제출(4.3절). 글을 쓰지 않으므로 `--no-pr`가 없습니다 |
| `survey write --plan PATH_OR_S3_URI [--no-pr]` | 계획 파일로 서베이 글을 쓰거나 `--remote`로 제출(4.3절). `--remote`이면 로컬 계획을 먼저 `<s3_prefix>/surveys/<slug>/plan-<sha256 앞 16자>.json`에 올리고(내용별 키라 덮어쓰지 않음, `application/use_cases/survey_write.py::stage_plan_for_batch`) 그 URI로 제출합니다 |
| `publish MARKDOWN_PATH_OR_S3_URI [--no-pr] [--resolved]` | 실행이 저장했거나 거절한 글(고쳤을 수 있음)을 다시 검사하고 실행의 브랜치에서 PR을 열거나 갱신(`entrypoints/runtime.py::run_publish`, 2.4절). `--resolved`는 실행의 차단 문제를 고쳤다는 뜻으로, 차단 대신 확인할 체크리스트 항목으로 바꿉니다. 로컬에서만 실행합니다 |
| `status JOB_ID [--wait] [--timeout S]` | Batch 상태, 시작된 작업의 CloudWatch 로그 그룹·스트림(`log_group`, `log_stream`), 결과가 없는 작업의 진행(`progress`: 현재 단계, 모델 호출 수, 추정 비용, 마지막 보고 시각, Batch 시도 번호. 결과 없이 끝난 작업이면 마지막 보고. worker가 모델 호출 뒤 30초에 한 번까지 `<s3_prefix>/progress/<job_id>.json`에 씀, `adapters/aws/batch.py::ProgressReporter`)과 결과 매니페스트 조회(`adapters/aws/batch.py::describe_job`, `wait_for_job`). `--timeout` 기본값은 14,400초(4시간, `DEFAULT_WAIT_SECONDS`) |
| `cancel JOB_ID` | 원격 작업 중지 요청(`adapters/aws/batch.py::cancel_job`, `TerminateJob`). 시작 전이면 취소되어 결과를 남기지 않고, 실행 중이면 종료되어 결과에 중단으로 남습니다. Batch는 비동기로 멈추므로 결과에는 요청 당시 상태(`previous_status`)와 요청 직후 상태(`status`, 그 사이 끝난 작업이면 `SUCCEEDED`)를 담습니다. 이미 끝난 작업은 거부(종료 코드 2)합니다. 로컬 자격 증명에 `batch:TerminateJob` 권한이 필요하고, 스택의 실패 알림은 이 사유로 멈춘 작업을 알리지 않습니다 |
| `costs --since D [--until D] [--by kind\|stage\|model\|day] [--billed]` | 기간 `[since, until)`(UTC 날짜, `--until` 기본값은 내일)의 결과 매니페스트로 실행 비용을 묶어 보고(`application/use_cases/costs.py::report_costs`, 11장). `--by` 기본값은 `kind`, `--billed`는 Cost Explorer 청구액을 더함. S3 버킷이 없으면 실패(종료 코드 4) |
| `worker --request JSON` | Batch 진입점. `AWS_BATCH_JOB_ID`를 작업 ID로 사용 |

`guide`의 문서 URL은 옵션 앞·사이·뒤 어디에 와도 됩니다(`guide DOC1 --reference R DOC2`). argparse는 옵션 뒤에 온 위치 인자를 남는 인자로 돌려주므로, `cli.py::parse_args`는 `parse_known_args`로 파싱한 뒤 명령이 `guide`이고 남은 인자가 모두 `-`로 시작하지 않으면 문서 URL(`urls`)에 덧붙입니다. 그 밖의 남은 인자는 사용법 오류(`unrecognized arguments`)입니다.

stdout에는 JSON 객체 하나만 출력하고 로그는 stderr로 보냅니다. 인자 누락 같은 사용법 오류도 사용법은 stderr로, `{"status": "rejected"}`는 stdout으로 내고 2로 끝납니다. 종료 코드의 정본은 `cli.py` 모듈 docstring이고, `JobResult.status`의 `succeeded`·`failed`·`rejected`가 각각 0·1·2입니다(`_EXIT_BY_STATUS`). 다만 PR을 요청했고 GitHub 연동이 켜져 있는데 PR 생성이 실패하면 산출물은 저장된 `failed` 결과에 `pr_error`가 붙고 5(`EXIT_PR_FAILED`, `cli.py::result_exit_code`)로 끝납니다. `status`도 그 결과 매니페스트에 같은 코드를 돌려줍니다. `publish`도 실행과 같은 코드를 씁니다(글이 아직 규칙을 어기면 1, 글이나 그 옆의 게시 요청이 없거나 읽을 수 없으면 2, PR 실패는 5). 로컬 실행이 설정·자격 증명 문제로 시작하지 못해도 `failed`(1)입니다.

`--remote`는 `SubmittedJob`을 출력하고 0으로 끝납니다. 로컬 자격 증명에는 `batch:SubmitJob`과 `batch:ListJobs` 권한이 필요합니다. SubmitJob에는 멱등성 토큰이 없으므로 SDK가 다시 보내지 않게 하고(`adapters/aws/batch.py::submit_job`), 작업 이름 끝에 임의 6자리를 붙입니다. 요청 제한이나 연결 실패처럼 접수되지 않은 것이 확실한 실패만 잠시 뒤 한 번 더 제출합니다. 시간 초과·5xx처럼 접수됐을 수 있는 실패 뒤에는 이름으로 두 번(3초 간격) 찾아 그 작업을 쓰고, 찾지 못하면 다시 제출하지 않고 "may have been submitted" 오류로 멈춥니다(중복 실행보다 확인 요청이 낫습니다). `status`는 결과 매니페스트가 있으면 그 상태의 종료 코드를 돌려줍니다. 없으면 Batch가 `FAILED`일 때 1, 아직 끝나지 않았거나 `--wait`가 시간 초과되면 3, `SUCCEEDED`인데 매니페스트가 없으면 0입니다. `--wait` 중 Batch 조회나 결과 매니페스트 읽기의 요청 제한·5xx·네트워크 오류는 건너뛰고 계속 조회합니다.

`--remote`, `status`, `cancel`, `costs`가 실패하면(자격 증명, 설정, Batch·S3·Cost Explorer API 오류) `{"status": "error"}`와 종료 코드 4를 냅니다. 다만 `survey write --remote`가 올릴 계획을 읽을 수 없으면(파일 없음, JSON 아님, 버킷 없음, 설정한 버킷이 아닌 `s3://` 계획(`cli.py::_check_plan_bucket`)) 입력 문제이므로 `{"status": "rejected"}`와 종료 코드 2입니다. 작업 실패(1)와 구분하기 위해서이며, 이때 원격 작업의 상태는 알 수 없습니다.

### 2.2 JobRequest와 JobResult

`domain/jobs.py::JobRequest`는 실행 하나를 완전히 기술합니다. `extra="forbid"`이며, 논문 요청은 `source`를, 가이드 요청은 `urls`(문서)나 `reference_urls`(참고 자료) 중 하나 이상을 요구하고 섞어 쓰면 거부합니다.

| 필드 | 대상 | 기본값 |
| --- | --- | --- |
| `kind` | 전체 | 필수(`review`, `summarize`, `guide`, `survey_plan`, `survey_write`) |
| `source` | review, summarize | 필수 |
| `repo_urls`, `parse_pdf` | review, summarize | `[]`, `false` |
| `paper_author` | review, summarize | 없음. 논문에 소속이 없을 때 쓰는 소속(속성 모델과 OpenAlex 값보다 우선) |
| `engine` | review, summarize | 없앤 필드(ADR 0005). 대기열에 남은 요청의 `sections`·`null`은 경고하고 버리고, `evidence`는 이유를 밝혀 거부합니다. 다른 종류에 주면 `extra="forbid"`로 거부합니다 |
| `max_cost_usd` | survey_plan 밖 전체 | 없음(설정값). 이 실행의 비용 상한(USD) |
| `urls`, `reference_urls`, `search_queries`, `discover_subpages` | guide | `[]`, `[]`(둘 중 하나 이상 필수), `[]`, `true` |
| `topic`, `paper_ids`, `reference_urls`, `since_year`, `until_year` | survey_plan | `topic` 필수, `[]`, `[]`, 없음, 없음. 다른 종류에 `topic` 등을 주면 거부하고, `since_year`가 `until_year`보다 늦거나 `paper_ids`에 arXiv ID·URL·DOI가 아닌 값, `reference_urls`에 http(s) URL이 아닌 값이 있어도 거부합니다(`domain/survey/plan.py::parse_paper_id`, Batch 제출 전) |
| `plan` | survey_write | 필수. 로컬 경로 또는 설정한 버킷의 `s3://<bucket>/<key>`. `plan`, `create_pr`, `fresh`, `max_cost_usd` 밖의 필드를 주면 거부하고, 다른 종류에 `plan`을 주면 거부합니다 |
| `fresh_sources` | guide | `false`. 저장한 수집 자료를 쓰지 않고 출처를 새로 수집 |
| `fresh` | review, summarize, guide, survey_write | `false`. 단계별 checkpoint와 근거 캐시를 읽지 않고(쓰기는 함) 모든 단계를 새로 계산. 가이드는 `fresh_sources`도 뜻함(`JobRequest.fresh_gathering`). survey_plan에 주면 거부 |
| `create_pr` | 전체 | `true`(GitHub 연동이 켜져 있을 때만 의미, survey_plan은 쓰지 않음) |

서베이 두 종류는 자기 행의 필드, `create_pr`, 그리고 survey_write만 `fresh`와 `max_cost_usd`를 받습니다. 다른 행의 필드에 기본값이 아닌 값(`parse_pdf: true`, `discover_subpages: false` 포함)을 주면 거부합니다.

로컬 CLI와 Batch worker는 같은 객체를 씁니다. `--remote`는 `JobRequest.model_dump_json(exclude_defaults=True)`를 Batch 파라미터 `request` 하나로 넘기고, 작업 정의의 명령은 `["python3", "-m", "scholar_lens", "worker", "--request", "Ref::request"]`입니다(`scripts/deploy_infra.py::JOB_COMMAND`). 두 경로가 같은 파서를 쓰므로 인자 계약이 어긋나지 않습니다. 기본값인 필드는 보내지 않으므로, 새 필드를 쓰지 않는 요청은 그 필드가 생기기 전에 배포한 worker 이미지(`extra="forbid"`)도 받습니다. 새 필드(예: `reference_urls`)를 쓰는 요청은 `cdk deploy --all`로 이미지를 갱신한 뒤에만 원격 실행됩니다(`tests/integration/test_jobs.py`가 `reference_urls` 이전 worker의 필드 집합 사본으로 검증).

`domain/jobs.py::JobResult`에는 `status`, `title`, `markdown_path`, `plan_path`(로컬 survey_plan 실행의 계획 파일, 이때 `s3_uri`는 그 S3 사본), `s3_uri`, `pr_url`, `pr_error`(산출물은 저장했지만 요청한 PR을 만들지 못한 실패 실행에만), `warnings`, `blocking`(그대로는 병합하면 안 되는 문제. `warnings` 앞에도 표시. `--no-pr` 실행은 이 문제가 있어도 `succeeded`), `violations`, `error`, `job_id`, `revision`(이 결과를 만든 이미지의 커밋. Batch 이미지에서만, 시작 전에 거부된 요청에도 들어감), `duration_seconds`, 토큰 수, `estimated_cost_usd`, `usage`(단계·모델별 사용량, 11장)가 들어갑니다. Batch 실행은 이 결과를 `s3://<bucket>/<s3_prefix>/results/<job_id>.json`에 저장하고(`adapters/aws/batch.py::write_result_manifest`), `status`가 이를 읽어 붙입니다. Batch 실행의 결과는 컨테이너와 함께 사라지는 로컬 경로(`markdown_path`, `plan_path`)를 비우고 `s3_uri`만 남깁니다(`entrypoints/runtime.py::run_job`).

### 2.3 실행 수명주기

`entrypoints/runtime.py::run_job` 순서는 다음과 같습니다.

1. `Config.load()`와 `build_context`로 boto 세션(기본 리전, Bedrock 리전)과 S3 핸들러를 만듭니다.
2. AWS 안에서는 SSM SecureString에서 비밀값을 환경 변수로 읽습니다(`load_secrets_from_ssm`). 로컬은 `.env`를 씁니다.

논문 리뷰·요약은 논문을 읽은 직후, 작성을 시작하기 전에 논문 자신이 정하는 front matter(발행 조직, 주제와 표지)를 발행 때와 같은 규칙으로 미리 검사합니다(`application/use_cases/paper.py::_checked_metadata`, `domain/validation.py::paper_metadata_errors`). 어긋나면 비용이 들기 전에 `PaperMetadataError`(rejected)로 멈추고, 논문이 조직을 적지 않았으면 `--paper-author`로 주라고 알립니다.
3. 파이프라인을 실행합니다. 입력 오류는 `rejected`, `PostValidationError`는 `failed`와 `violations`, `PostAssetError`(논문 그림을 저장하지 못함)는 `failed`, 그 밖의 예외는 `failed`로 기록합니다. 글을 저장한 뒤 블로그 PR 생성이 실패하면(`PublishError`, `application/run.py::publish_artifact`) 경로(`markdown_path`·`s3_uri`)는 그대로 두고 `failed`와 `pr_error`를 기록합니다. worker는 이때 실패 알림을 보내고 10으로 끝납니다. 앞의 두 발행 오류는 `markdown_path`·`s3_uri`에 거부된 초안(`<slug>.rejected.md`)의 위치를 담습니다. `SystemExit`·`KeyboardInterrupt`는 정리 후 다시 던집니다. 로컬 실행의 Ctrl-C는 `cli.py::main`이 받아 `INTERRUPTED_ERROR`인 `failed` 결과를 JSON으로 출력하고 1로 끝냅니다.
4. `finally`에서 지표를 보내고, AWS 안에서 `TOPIC_ARN`이 있으면 성공·실패 모두 SNS로 알리며(`format_result_notification`), Batch 실행이면 결과 매니페스트를 저장합니다.

worker는 SIGTERM을 `SystemExit`로 바꿔(`cli.py::_raise_on_sigterm`) Batch 시간 초과나 취소, 호스트 종료 때도 4단계가 실행되게 합니다. 파이프라인은 `asyncio.run` 대신 `entrypoints/runtime.py::run_coroutine`으로 돌려, 중단 시 작업자 스레드에서 진행 중인 Bedrock 호출을 기다리지 않고 바로 정리 단계로 갑니다(Batch는 SIGTERM 약 30초 뒤 SIGKILL). 이때는 비용 지표와 매니페스트를 보내고(`INTERRUPTED_ERROR`) SNS 실패 알림은 보내지 않습니다. SIGKILL이나 호스트 소실로 끝난 실행만 지표와 매니페스트가 남지 않습니다. 정상 종료는 인터프리터가 남은 작업자 스레드를 기다리므로, worker는 정리 뒤 중단된 실행의 `JobResult`를 stdout에 출력하고 `os._exit(143)`으로 바로 끝납니다(`cli.py::_work`). `run_job` 밖에서 받은 SIGTERM(실행 시작 전이나 결과 출력 뒤)은 더 출력하지 않습니다. 호스트가 사라졌으면 Batch가 재시도하고, 최종 실패면 EventBridge 규칙이 알립니다. 시작하지 못하는 작업도 알립니다. 작업 대기열은 인스턴스 용량을 얻지 못한 작업을 60분 뒤, 맞는 인스턴스 유형이 없거나 컴퓨팅 환경의 vCPU 상한보다 많은 vCPU를 요구한 작업을 10분 뒤 취소하고, 그 실패가 같은 규칙으로 알려집니다. 앞선 작업이 vCPU 상한을 쓰고 있어 기다리는 작업은 정상적인 대기라 취소하지 않습니다.

`run_job` 밖의 실패(잘못된 요청 JSON, 런타임 모듈 import 실패 등)는 `cli.py::_work`가 받아 `entrypoints/runtime.py::record_unstarted_run`으로 알림과 매니페스트를 남깁니다. worker는 실패 알림을 보낸 뒤 로컬 CLI와 다른 종료 코드 10(실패)·11(거부)(`APP_REPORTED_EXIT_CODES`)로 끝납니다. 1·2는 worker 코드가 돌기 전의 Python 오류·인자 오류와 겹치기 때문입니다. 실패 알림을 보내지 못하면(`run_job` 안이든 밖이든, `JobResult.notification_failed`) 4로 끝나 EventBridge 규칙이 대신 알립니다.

### 2.4 재개와 `publish`

**재개.** 근거 장부 엔진(`application/post_engine.py::PostEngine.staged`, `application/checkpoints.py`)은 핵심 대상, 개요(잘못된 근거·다른 SDK 근거·빈 절을 뺀 뒤), 확정된 절(`verify_and_fix` 뒤), 글 전체 검토 결과, TL;DR을 단계마다 저장합니다(가이드·서베이. 리뷰·요약의 sections 엔진은 단계를 저장하지 않음). 키는 checkpoint 형식 버전(`CHECKPOINT_VERSION`), 글 종류(`PostSpec.name`), 단계 이름, 바로 앞 단계 결과의 해시, 그 단계의 입력(프롬프트 본문, 그 단계가 쓰는 시스템 프롬프트의 해시, 그 단계가 읽는 설정)의 해시입니다. 개요의 입력에는 근거 장부와 핵심 대상이 들어가고, 개요를 다시 묻는 검사가 바뀌면 아래 검사 코드 버전이 저장된 개요와 그 뒤 단계를 다시 계산하게 합니다. 단계 저장본은 검사 코드의 버전(`domain` 패키지와 엔진 모듈 소스의 해시, `adapters/checkpoint_version.py::check_code_version`) 아래 `checkpoints/<버전>/`에 둡니다(`VersionedCheckpoints`). 검사·정리·편집 규칙의 코드가 바뀌면 재개하거나 같은 입력으로 다시 실행해도 저장본을 쓰지 않고 다시 계산하며, 근거 읽기 캐시는 그대로 씁니다. 앞 단계 결과가 키에 들어가므로 입력이 바뀌면 그 단계와 뒤 단계만 다시 계산하고, 키가 입력 해시라 저장본이 있으면 언제나 이어 가도 안전합니다. 저장소는 근거 캐시와 같은 `TextStore`(`adapters/scholarly/survey_documents.py::EvidenceTextStore`, 로컬 디렉터리와 S3 접두부)의 `checkpoints/<kind>/<stage>/` 영역입니다(포트 `TextStore`, 별칭 `CheckpointStore`). Batch 재시도는 새 컨테이너에서 같은 설정으로 같은 S3 위치를 읽으므로 그대로 이어 갑니다. 작업 역할의 S3 권한(`<s3_prefix>/*`)이 이 영역을 포함합니다.

뒤 단계가 읽는 작성기 상태는 다음과 같이 복원합니다. PR 메모, 차단 문제, 사실 확인 판정(`VerdictCache`)은 단계마다 그 단계가 더한 것을 함께 저장해 순서대로 다시 넣습니다(`WriterState`). 절에 등록된 검사(글 전체 수정이 실행하는 검증기 묶음)는 개요, 근거 장부, 앞 절로 작성기와 같은 코드로 다시 만들고, 그 검사가 읽는 원문 구간은 저장한 초안으로 다시 계산합니다. 불러온 절은 다시 검사하지 않습니다. 비용 상한(`max_cost_usd`)은 현재 시도의 지출만 셉니다(`adapters/bedrock/usage.py::TokenUsageTracker._count`). 불러온 단계는 호출이 없으므로 다시 세지 않고, 상한에 걸려 멈춘 실행을 재개하면 남은 단계에 상한만큼 더 쓸 수 있습니다. `--fresh`(`JobRequest.fresh`, `RunContext.fresh`)는 근거 캐시와 checkpoint를 읽지 않고 쓰기만 하는 저장소(`FreshStore`)를 씁니다. 그래서 그 실행의 결과는 다음 실행이 이어 쓸 수 있습니다.

**`publish`.** `Publisher.publish`는 저장한 글과 거절된 글(`<slug>.rejected.md`) 옆에 글 본문을 뺀 게시 요청을 `<name>.request.json`(`domain/publishing.py::SavedPublishRequest`, `extra="forbid"`, `version: 1`)으로 남기고, S3에서도 `posts/`·`rejected/` 사본 옆에 둡니다. 거절된 글의 현지화한 이미지는 `rejected/blog-images/<slug>/`에 올립니다. 요청에는 글 파일 이름(`post_name`)도 들어가 나중의 게시가 같은 이름으로 검증합니다. 읽을 때 `post_name`은 `^\d{4}-\d{2}-\d{2}-` 뒤에 소문자·숫자·하이픈 슬러그(예전 슬러그의 `2.5`·`v3.2` 같은 점 하나는 허용, `/`·`..`는 불가)여야 하고, `published_path`는 `_posts/` 바로 아래의 그런 이름의 `.md`여야 합니다(`domain/publishing.py::POST_NAME`, `is_post_file`). 어긋나면 입력 거부(종료 코드 2)입니다. `publish`는 글과 요청을 읽고(위반 주석은 뗌) `application/run.py::publish_artifact`로 결정적 후처리, 이미지 현지화, 블로그 규칙 검사, 저장, S3 업로드, PR을 실행 마지막 단계와 똑같이 합니다. 브랜치 키(`branch_id`)가 같으므로 PR을 새로 만들지 않고 갱신합니다. 이미지 현지화는 글이 이미 `/assets/images/`로 가리키는 준비된 이미지를 지우지 않고 둡니다. S3의 글은 실행의 작업 디렉터리 이름으로 로컬 `papers/` 아래에 받습니다. `publish`는 로컬에서만 실행합니다. 원격 실행은 작업 계약에 새 종류를 더해야 하지만, 모델 호출이 없는 몇 초짜리 단계라 이점이 없습니다.

## 3. 리뷰 워크플로

이 장은 리뷰를 쓰는 sections 엔진입니다(4.4절). `sections_engine/explainer.py::PaperReviewer.run`은 계획 → 보강 → 집필·검수 → 편집 → 마무리 다섯 단계입니다. 독자는 일반 DS/MLE로 고정하며(`adapters/bedrock/prompts/base.py`의 `READER_PROFILE`), 모든 단계가 같은 독자 정의를 공유합니다.

### 3.1 계획

- 입력: 논문 전체를 문장 단위로 번호 매긴 텍스트(`domain/review_plan.py::number_sentences`), 그림 목록(`F<n>`과 원문 마커), 참고문헌 목록(`R<n>`), 코드베이스 요약, 번역 지침.
- 모델: `paper_planning_model_id`, effort는 `planning_effort`(기본 `high`). 계획과 전체 편집이 이 값을 쓰고, 근거 장부 엔진의 리뷰 개요도 같은 값을 씁니다(4.5절).
- 출력: `<plan>` 안의 JSON을 `domain/review_plan.py::ReviewPlan`으로 검증합니다. 해석에 실패하면 오류를 붙여 한 번 더 요청하고, 그래도 실패하면 `PlanError`입니다.

계획의 절(`PlannedSection`)마다 제목, 목적, 원문 문장 범위, 반드시 다룰 항목(`must_cover`), 난이도(`easy`/`medium`/`hard`)와 근거, 중요도(`context`/`supporting`/`core`), 선수 개념(참고문헌 연결 가능), 이 절이 맡는 개념, 그림, 코드 필요 여부가 있습니다. 계획 전체에는 용어집, 서사 흐름, 제외 구간이 붙습니다.

용어 규칙(`domain/prompts/rules.py::TERMINOLOGY_RULES`)은 계획, 집필, 검수, 편집, 마무리, 요약과 가이드 프롬프트가 함께 씁니다. 번역 지침(`assets/translation_guideline.json`, 로컬에 없으면 S3 사본)에 있는 용어는 지침의 표기를 따르고("어텐션", "트랜스포머"처럼 음차한 표기도 포함), 그 밖의 기술 용어는 자연스러운 번역이 있으면 번역합니다. 고유명사와 제품·API·모델·코드 이름, 자연스러운 번역이 없는 용어는 영어로 둡니다. 용어집에는 표기만 적고 괄호를 붙이지 않으며, 집필자가 글에서 처음 쓸 때 한 번만 영어를 괄호로 덧붙입니다("연속 배칭(continuous batching)"). 영어 단어에 한국어 어미를 붙이지 않으며("prefill합니다" 대신 "prefill 단계에서 처리합니다"), 이 규칙은 코드로도 찾습니다(6.2). 번역 지침(`application/run.py::load_translation_guideline`)은 리뷰의 계획·집필, 요약, 가이드의 개요 호출이 받고, 리뷰의 검수·편집·마무리와 가이드의 집필·평가는 지침을 반영한 용어집을 받습니다.

한국어 문체 규칙(`domain/prompts/rules.py::KOREAN_STYLE`)은 `STYLE_RULES`에 들어 있어 리뷰의 집필·검수·편집·마무리, 요약, 가이드와 서베이의 집필이 함께 받습니다. 번역문이 아니라 한국 엔지니어가 동료에게 쓰는 글처럼 "입니다"체로 쓰고, 표 칸은 명사구나 "입니다" 문장 중 하나로 표마다 한 형태로 맞추며, 생성 글과 블로그의 사람이 다듬은 글(Insights)을 1,000음절당 빈도로 비교해 차이가 컸던 다섯 유형을 고쳐 쓴 예와 함께 둡니다. 명사 틀("~다는 점입니다", "~음을 보였습니다"), 조사 직역("~와의", "~에 대한", "~에 있어서"), 행위자를 숨기는 피동과 이중 피동, 영어식 기본 동사(가지다, 수행하다, 역할을 하다), 상투 문장("직관은 다음과 같습니다.", "결국 …라는 것입니다", 그냥 일어나는 일에 붙인 "할 수 있습니다")입니다. 목록 앞에서 콜론을 붙인 "다"(`셋입니다:`)는 마침표로 끝내고 목록을 잇습니다. 리뷰 검수자(`PaperSectionCheckPrompt`)는 `NATURALNESS_CHECK`로 번역투 문장을 인용하고 고친 문장을 함께 냅니다. 막는 결함(`must_fix`)은 두 가지뿐입니다. (a) 문법이나 행위자가 뜻을 바꾸거나 흐리는 문장, (b) 인용과 코드 밖에서 "다"체로 끝난 산문 문장(표 칸 포함)입니다. 그 밖의 어색한 문장(이중 피동, 상투 문장 등)은 의견으로만 남깁니다. 서베이 마무리의 검색 설명과 요약 줄이기 호출은 한 줄 지시만 받습니다. 빈도로만 드러나는 유형은 정상적인 한국어에도 쓰이므로 코드로 세지 않고, 뜻이 하나뿐인 표지만 `writing_issues`가 찾습니다(6.2).

`domain/review_plan.py::normalize_plan`이 계획을 코드로 보정합니다.

- 문장 범위를 논문 길이에 맞게 자릅니다.
- 어느 절에도, 제외 구간에도 속하지 않은 3문장 이상 구간은 가장 가까운 앞 절에 붙입니다. 원문이 조용히 빠지지 않습니다.
- 그림 하나는 한 절에만 배정하고, 모르는 ID는 버립니다.
- 개념 하나는 한 절만 맡습니다. 다른 절은 그 개념을 참조만 합니다.
- `max_sections`를 넘는 절은 마지막 절로 합칩니다.
- 목표 분량은 `domain/review_plan.py::target_words`가 항목 난이도 기본값(쉬움 60, 중간 200, 어려움 450단어 상당)의 합에 중요도 계수(0.8/1.0/1.3)를 곱해 정하며, 절마다 최소 250단어입니다.
- 리뷰 전체 예산은 `7000 × (1 + 0.6 × 어려운 항목 비율)`입니다(`review_word_budget`). 계획이 배경(`importance: context`)으로 표시한 절은 먼저 함께 줄여 예산의 15%(`MAX_CONTEXT_SHARE`) 쪽으로 맞추고(항목 비율의 하한과 절 하한은 유지하므로 넘을 수 있음, 배경 절만 있는 계획은 줄이지 않음), 나머지 절은 예산에서 배경 몫(15%)을 뺀 만큼에 맞춥니다. 넘치면 쉬움·중간 항목만 한 비율로 줄이고(최대 절반까지), 어려운 항목은 그래도 예산의 1.3배를 넘을 때만 1.3배 쪽으로 줄이되 기본값의 0.8배(항목당 360단어) 아래로는 줄이지 않으므로 어려운 논문은 예산을 넘을 수 있습니다.

### 3.2 보강

LLM 라우팅 호출 없이 계획을 따릅니다(`PaperReviewer._enrich`). 참고문헌에 연결된 선수 개념만 `CitationSummarizer.summarize`로 요약하고, `needs_code`인 절만 `CodeRetriever.search_similar_code`로 코드를 찾습니다. 실패한 조회와 실패 표시가 붙은 요약은 버리며, 보강 실패가 실행을 멈추지 않습니다.

### 3.3 집필과 검수

집필(`_write`)은 절마다 다음을 받습니다.

- 전체 개요(`render_outline`)와 해당 절 지시서(`render_brief`)
- 그 절의 원문(다른 절에 배정된 그림 마커는 제거, `section_source`)
- 보강 자료, 용어집, 다른 절이 맡은 개념(`concepts_owned_elsewhere`), 지금까지 쓴 절 전체

쉬운 항목은 한두 문장으로, 어려운 항목은 직관 → `$$` 수식 → 작은 예제 → 그림 순으로 씁니다. 길이 때문에 끊을 때만 `has_more`로 이어 쓰며 최대 `MAX_CONTINUATIONS`(4)번입니다.

검수(`_check`)는 지시서, 원문, 측정한 분량과 목표 분량을 보고 0–100점과 빠진 항목(`missing_items`), 반드시 고칠 결함(`must_fix`: 반복, 다시 계산하면 틀리는 수치, 근거 없는 주장·그림 설명, 자연스러움 검사가 막는 문장), 개선 의견을 돌려줍니다. 배점은 누락 없음 30, 깊이 25, 원문 충실도 25, 흐름 20이며, 빠진 항목이 하나라도 있으면 점수 상한은 69입니다. 코드가 찾은 규칙 위반(`domain/markdown/lint.py::writing_issues`: 원 논문 번호 참조, 영어 어간+한국어 어미, 글 자체 지칭, 단일 `$` 수식, 그대로 옮긴 그림 표식, "(미검증)" 같은 독자용 검증 유보 문구, 이중 피동, "에 있어서는"·"에 있어서의"·"~함에 있어" 같은 닫힌 직역 패턴(맨 "에 있어서"는 세지 않음), 헤딩 밖의 `~다:` 종결)도 `must_fix`에 더합니다. 절은 점수가 `min_quality_score` 이상이고 빠진 항목과 `must_fix`가 없을 때만 통과하며, 그렇지 않으면 지금까지 가장 좋은 초안과 지적을 함께 넘겨 고쳐 쓰게 합니다. 초안 순위는 통과 여부 → 게시 가능 여부(게시를 막는 오류 없음) → 점수 → 막는 결함 수 순이고(`domain/review_plan.py::draft_rank`), 기각된 수정본의 문제도 다음 지적에 붙입니다. 초안 수는 `max_synthesis_attempts`가 상한이고, 절은 계획된 `##` 제목으로 시작하게 맞춥니다(`ensure_section_heading`).

### 3.4 전체 편집

절을 모두 이은 글 전체를 한 번 편집합니다(`_edit`, 기획 모델 사용). 입력은 글, 논문 원문, 계획의 핵심 항목 목록, 용어집입니다. 출력은 `<edit><find>…</find><replace>…</replace></edit>` 블록 목록이고(LaTeX와 `&`를 그대로 담기 위해 JSON이 아닌 태그 형식), `domain/review_plan.py::apply_edits`가 다음 조건에서만 적용합니다.

- `find`가 현재 글에 정확히 한 번 나와야 합니다.
- `## ` 헤딩은 지우거나 바꾸거나 강등할 수 없습니다. 중복된 `###`·`####` 소절은 통째로 지울 수 있습니다.
- 그림, 디스플레이 수식, 표의 유일한 사본을 지우는 편집은 거부합니다.
- 편집은 `MAX_EDITS`(40)개까지입니다.

편집자가 누락 항목을 보고하거나 적용되지 못한 편집이 있으면 그 목록을 붙여 한 번 더 편집하며, 횟수는 `max_edit_rounds`(기본 2, 0이면 편집 생략)가 상한입니다.

### 3.5 마무리

`PaperFinalizationPrompt`가 편집된 글에서 네 가지를 만듭니다.

- `subtitle`: 제목의 출력 언어 번역
- `description`: front matter의 검색 설명. 모델·방법 이름으로 시작하는 120–160자 평문, 수치는 TL;DR이나 초록에 있는 것만
- `key_takeaways`: `## TL;DR` 아래 `###` 질문 4개, 질문마다 2–4문장 또는 2–4개 글머리표와 핵심 수치
- `closing`: `## 한계와 시사점`(강점, 구체적 한계, 적용 시점, 확실한 후속 연구)

`_finalization_problems`가 구조와 함께 수치를 코드로 확인합니다. TL;DR의 모든 수치는 논문 본문에, 설명의 모든 수치는 남기는 TL;DR(시도마다 부분별로 남기므로 그 시도의 TL;DR이 아닐 수 있음)이나 초록에 있어야 하고(`domain/validation.py::unsourced_numbers`, 6.3), 설명은 `description_problems`(평문, 길이)를 통과해야 합니다. 마무리 프롬프트는 초록도 입력으로 받습니다. 문제가 있으면 한 번 다시 요청하고, 그래도 남으면 PR 메모로 남깁니다. 마크업이 남은 설명과 페이지 `<title>`(논문 제목, 한국어 글은 " 논문 리뷰"를 붙인 길이, `domain/validation.py::paper_page_title`)보다 길지 않은 설명은 버려 블로그가 만들게 하고 PR 메모로 남깁니다. `run()`은 `ReviewText(body, key_takeaways, closing, subtitle, description)`을 돌려주고, `domain/post_format.py::format_review`가 TL;DR → 본문 → 한계와 시사점 → 참고문헌 순서로 조립합니다.

**주장 대조.** TL;DR과 마무리 절은 편집된 글만 보고 쓰므로, 블라인드 판정에서 이 엔진의 사실 오류(비교·순위, 결과의 범위, 논문이 실제로 시험한 한계)가 가장 많이 나온 곳입니다. 마무리 뒤 평가 모델(`PaperFinalCheckPrompt`)이 두 부분과 검색 설명의 문장을 논문 본문(프롬프트 태그를 무력화한 원문을 `fit_text`로 맞춤)과 대조합니다. 깨끗한 답은 `- none`이며, 태그가 없거나 빈 답은 판정 없음으로 봅니다. 문제가 나오면 그 목록을 `repair_note`로 붙여 마무리를 한 번 더 요청하고, 형식이 맞고 다시 대조했을 때 문제가 줄었을 때만 새 TL;DR과 마무리 절을 씁니다. 설명은 수정과 함께 쓴 새 답의 설명이 새 TL;DR과 맞으면 그것을, 아니면 기존 설명을, 둘 다 맞지 않으면 비워 블로그가 만들게 하며, 다시 대조할 때 함께 읽습니다. 부제는 대조하지 않습니다. 남은 문제, 대조 실패(형식을 어긴 답 포함), 예산 소진이나 오류로 대조나 수정을 못 한 경우는 그 이유와 함께 PR 메모로 남기고, 다 쓴 리뷰는 그대로 둡니다(`_checked_claims`, 권한 오류만 실행을 멈춤).

**본문 대조.** 편집 단계 뒤에는 평가 모델(`PaperTextCheckPrompt`)이 본문 전체를 논문과 대조합니다(`_checked_body`, `explanation.check_body_claims`, 기본 켜짐). 두 대조 모두 수치마다 그 수치를 쓴 논문 구절을 가장 가까운 제목과 표 머리글과 함께 넘깁니다(`domain/validation.py::number_sources`). 그래서 수치가 붙은 모델·벤치마크·설정이나 비교 순서가 논문과 다른지 볼 수 있습니다. 문제가 나오면 편집기에 한 번 고치게 하고, 다시 대조했을 때 문제가 줄거나, 수가 같으면서 wrong이 늘지 않고 지적된 문장이 모두 바뀌었을 때만 고친 본문을 씁니다(`domain/quoted.py::fix_kept`). 남은 문제와 대조 실패는 PR 메모로 남깁니다. 수정 단계를 거친 뒤에도 남은 주장 문제는 한 문장씩 다시 다룹니다(`sections_engine/explainer.py::_resolve_claims`, `PaperClaimResolvePrompt`, 편집 모델, 논문은 호출 사이에 캐시). 고쳐 쓰는 호출은 먼저 그 문장을 논문과 직접 대조해(검사의 정밀도가 약 44%였음) 맞으면 그대로 두고 "다시 읽어 보니 논문이 뒷받침함" 표시를 붙이며, 틀리면 논문이 말하는 범위로 좁힌 문장을 냅니다. 상한(`MAX_RESOLVED_CLAIMS`) 안에서는 wrong 문제를 unsupported 문제보다 먼저 다룹니다. 고친 문장은 하나씩 바로 반영하고, 다음 문장은 그렇게 바뀐 글에서 다시 찾으므로 한 문단(Markdown에서는 한 줄)의 여러 문장을 모두 고칠 수 있습니다. 이미 판정했거나 고친 문장에 대한 다른 지적은 다시 다루지 않습니다. 고친 글을 한 번 다시 검사해 다시 지적된 문장은 그 줄의 그 문장만 원래대로 되돌리고, 같은 줄의 다른 고친 문장은 둡니다. 재검사의 지적 중 처음 목록에 있던 문장에 대한 것만 남은 문제로 두고, 그 밖의 새 지적은 개수만 메모 한 줄로 남깁니다(내용은 실행 로그). 문장은 목록 기호, 인용 표시, 굵은 머리말(뒤따르는 괄호와 콜론 포함)을 뺀 문장 부분만 그 줄 안에서 바꿉니다. 제목·표 행·코드·수식 줄은 다루지 않고, 블록 표시로 시작하는 답과 원래 문장의 링크·인라인 수식·코드·각주 표시를 잃는 답은 쓰지 않습니다. 인라인 수식은 수식 정규화와 같은 규칙으로 찾으므로(`domain/markdown/math.py::inline_math_spans`, `stray_math_dollar`) "$86", "$86와 $120" 같은 가격의 `$`는 수식으로 보지 않습니다. 문장을 찾지 못하면 그 사실을 로그에 남기고, 찾지 못하거나 호출·재검사가 실패하면 글을 바꾸지 않고, 예산이 떨어지면 남은 문장을 고치지 않은 채 다 쓴 글을 유지합니다(권한 오류만 실행을 멈춤). TL;DR·마무리·설명도 같으며, 이 부분의 고친 글은 그 부분의 규칙(구조, 설명의 길이·수치·표시)을 새로 어기면 쓰지 않습니다. 이 과정 뒤에도 남은 주장 문제는 하나씩 별도 체크리스트 항목(항목 하나 600자까지, 넘으면 "…")으로, 엔진의 다른 메모보다 앞에 둡니다(`sections_engine/explainer.py::claim_items`, 요약도 같음). 항목은 한 번에 10개(`MAX_CLAIM_ITEMS`)까지이고, 나머지는 "…and N more claim item(s)" 한 줄로 세며 내용은 실행 로그에 남깁니다(PR 체크리스트가 곧 실행의 warnings이므로 따로 둘 곳이 없음). 수정 호출이 실패하거나 예산이 떨어져 고치지 못한 경우도 같은 항목으로, 그 이유를 앞에 붙여 넣습니다. 기준 미달로 남은 절의 항목은 계획의 제목이 아니라 작성자가 단 제목으로 찾고 부르며(편집 단계에 넘기는 목록도 같음), 항목이 인용한 문장이 모두 사라져야 해결된 것으로 봅니다. 항목이 없던 기준 미달 절은 메모 하나에 모아 적고, 항목이 모두 편집된 절은 할 일이 남지 않으므로 로그에만 적습니다. 초록이나 본문이 없어 요약하지 못한 인용 문헌도 로그에만 적고, 요약이 실패한 인용 문헌만 메모로 남깁니다. 그림에만 있는 수치(본문이 모델 이름 없이 말하는 값)는 이 대조로 가려낼 수 없습니다. 요약도 마지막에 같은 대조와 한 번의 수정을 거칩니다(`summary.check_claims`).

### 3.6 호출 수와 한계

8개 절 논문에서 계획 1회, 절마다 집필·검수 약 2–3회, 편집 1–2회, 본문 대조 1–2회(문제가 나오면 편집 1회 추가), 마무리 1회, 주장 대조 1–2회(문제가 나오면 마무리 1회 추가)입니다. 그 뒤에도 남은 주장 문제는 본문과 마무리 각각 최대 6문장(`MAX_RESOLVED_CLAIMS`)까지 문장마다 고쳐 쓰는 호출 1회(`claim_resolve` 단계, 논문 전체를 입력으로 받되 호출 사이에 캐시)와 재검사 1회가 더 듭니다. 계획과 편집은 논문 전체를 입력으로 받고, 컨텍스트를 넘으면 `fit_text`가 뒷부분을 잘라냅니다. 이때도 미배정 구간 보정이 남은 문장을 절에 붙입니다. 모든 단계는 `max_total_tokens` 예산 가드를 거칩니다.

## 4. 요약, 기술 가이드, 논문 서베이 파이프라인

### 4.1 요약

요약을 쓰는 sections 엔진입니다(4.4절). `sections_engine/summarizer.py::PaperSummarizer.summarize`는 파싱한 논문 전체(컨텍스트에 맞게 자름)와 코드베이스 요약으로 한 번 호출하고, 한국어 요약이 너무 길면 줄이는 호출을 한 번 더 합니다(`_shorten_if_long`, 구조가 깨지면 원문 유지). 그 뒤에도 게시를 막는 문제(`domain/quality_gate.py::publish_blockers`)가 남으면 그 문제만 고치는 표적 수정 호출을 한 번 합니다(`_fix_blockers`, `PaperSummaryFixPrompt`, 지시는 `sections_engine/section_loop.py::TARGETED_FIX`). 고친 글은 문제가 줄고 새 종류가 생기지 않으며 구조를 잃지 않을 때만(`sections_engine/section_loop.py::lost_structure`) 쓰고, 아니면 원문을 두어 발행 검증이 문제를 알립니다. 마지막으로 요약 전체를 논문과 대조하고(`_checked_claims`, `summary.check_claims`, 요약 모델), 문제가 나오면 표적 수정을 한 번 더 한 뒤 다시 대조해 문제가 줄었을 때만 씁니다(3.5절 본문 대조와 같은 규칙). 출력 태그는 `subtitle`, `description`, `summary`, `urls`입니다. 다시 요청하는 단계가 없으므로 TL;DR(앞 인용문)의 수치가 논문에 없거나 설명이 규칙(3.5)을 어기면 PR 메모로 남기고, 마크업이 있거나 페이지 `<title>`보다 길지 않은 설명은 버립니다. 요약은 `> **요약:**` 인용문과 `##` 절 다섯 개(연구 배경, 제안 방법, 구현 방식, 실험 결과, 의의와 한계)로 이루어지고, 실증 논문이면 결과 절에 무게를 둡니다. `domain/post_format.py::summary_with_tldr`가 앞의 인용문을 `## TL;DR` 절로 바꿔 블로그 규칙에 맞춥니다.

### 4.2 기술 가이드

`application/use_cases/guide.py::run_guide` 순서입니다. 자료 수집(1–4단계)은 `adapters/web/guide_research.py::TechGuideGenerator.gather`, 집필(5단계)은 근거 장부 엔진(`application/use_cases/guide.py::write_guide_with_evidence` → `application/guide_engine.py::EvidenceGuideEngine`)이 맡습니다. 설계 배경은 `docs/history/redesign.md` 3장, 평가 결과는 `eval/RESULTS.md` 3절입니다.

1. 문서 URL(위치 인자, 0개 이상)과 범위 안 하위 페이지를 수집합니다(`adapters/web/research.py::WebResearcher.research`). 참고 자료 URL(`--reference`를 반복해 0개 이상, `JobRequest.reference_urls`: 논문, 설계 문서, 심층 분석 글, 발표 페이지)은 하위 페이지 없이 가져와 참고 자료로 표시합니다(`PageContent.user_reference`). 공식 문서의 호스트와 버전(`OfficialDocs`)은 문서 URL로만 정하므로 참고 자료는 공식 문서가 되지 않습니다. 단, 요청한 문서와 같은 호스트·호환 버전의 페이지는 참고 자료로 넘겨도 공식 문서로 다루고, 문서 URL과 같은 참고 자료 URL은 문서로만 다루고 출처 목록에도 한 번만 넣습니다. 같은 페이지를 여러 표기로 주거나(대소문자, 끝 `/`), 같은 arXiv 논문을 초록·PDF·HTML·버전별 링크로 주어도 한 번만 가져옵니다(`domain/research.py::page_key`). 쿼리는 페이지를 고르므로(`openreview.net/forum?id=A`와 `?id=B`는 다른 글) 키에 남기되(`index.php?title=Install`도 별도 페이지) 매개변수 순서, 추적 매개변수(`utm_*`, `fbclid` 등)와 같은 페이지의 언어·탭만 고르는 매개변수(`lang`, `hl`, `locale`, `tab`, `tabs` 등)는 무시합니다(`domain/urls.py::normalize_url`). 한 페이지의 변형 링크가 여럿이면 쿼리 없는 링크를 가져옵니다. 앞 문서 URL의 하위 페이지로 이미 가져온 문서 URL은 다시 가져오지 않고, 리디렉션으로 이미 가진 페이지에 도착한 하위 페이지·참고 자료·검색 결과도 다시 넣지 않습니다. 페이지의 링크·이미지·meta refresh 대상 중 `urllib`가 읽지 못하는 URL(`http://[your-host]:8000/v1`, 범위 밖 포트)은 건너뛰고(`domain/urls.py::join_url`), URL 검사(`adapters/http/url_guard.py`)는 그런 URL을 안전하지 않은 URL로 거부합니다. 읽지 못한 참고 자료는 PR 체크리스트에 올립니다. 문서 URL 없이 참고 자료만 주면 공식 문서가 없는 가이드가 되며, 그 사실을 PR 체크리스트에 올립니다. arXiv 논문 링크(초록·PDF·HTML)는 검색 결과든 입력이든 논문의 HTML 렌더링(`arxiv.org/html/<id>`)으로 읽습니다(`domain/research.py::arxiv_paper_urls`). 렌더링이 없거나(404) 변환 실패 안내문뿐이면(읽을 수 있는 글자가 파서의 `MIN_PARSED_TEXT_CHARS` 미만) 초록 페이지를 한 번 읽습니다. 문서 사이트가 429·5xx로 답하면 `Retry-After`(최대 60초) 또는 5·15·45초(무작위 지연 포함) 뒤 3번까지 다시 묻고(`WebResearcher._get_page`, `PAGE_RATE_LIMIT_RETRIES`), arXiv의 429·5xx는 아래 공유 제한기를 거쳐 2번(`ARXIV_RETRIES`) 다시 묻습니다. 그래도 남은 429·5xx와 시간 초과·연결 오류는 대체 페이지로 넘어가지 않고 가져오기 실패로 기록하므로, 모든 입력이 이런 이유로 실패하면 `SourceFetchError`(재시도 가능한 실패)가 됩니다. 사이트의 `llms.txt` 색인도 페이지와 같은 크기 상한·마감 시간·arXiv 제한기로 읽습니다. arXiv로 가는 모든 요청은 arXiv API 클라이언트와 같은 프로세스 전역 제한기(`adapters/http/rate_limit.py::ARXIV_RATE_LIMITER`, 3초에 1회)를 거치고, 429를 받으면 이후 arXiv 요청을 `Retry-After`(없으면 30초, 최대 60초: `adapters/http/rate_limit.py::MAX_RETRY_AFTER_SECONDS`)만큼 미룹니다. 논문의 SVG 그림(`<object type="image/svg+xml">`)도 `<img>`처럼 이미지 목록에 넣고, 본문 텍스트의 이미지 마커는 목록에 남은 이미지만 남깁니다. `--reference`는 HTML 페이지나 arXiv 링크여야 하며, arXiv가 아닌 PDF는 읽지 않습니다.
2. 관련성 판정(`TechGuideRelevancePrompt`)을 문서 페이지와 그 하위 페이지만으로(문서 URL이 없으면 참고 자료로) 먼저 합니다. 통과하지 못하면 `NotTechnicalContentError`로 거부하므로 검색 비용이 들지 않습니다. 같은 호출이 문서가 다루는 명령·패키지 이름(`<commands>`)도 돌려주며, 시드 페이지에 단어로 나오는 이름만 씁니다. 하나도 없으면 이름 없이 진행하며, 사이트 호스트에서 이름을 짐작하지 않습니다(`domain/research.py::product_names`).
3. 검색 제공자가 있고 검색어가 주어지지 않았으면 계획 단계가 문서와 참고 자료를 보고 검색어를 만들고(`auto_research`, `max_research_queries`, 기본 6개), 상위 결과 페이지를 말뭉치에 넣습니다(`fetch_top_results`, 기본 12). 그중 `min_secondary_pages`(기본 3)개 자리는 공식이 아닌 1차 자료(논문, 설계 문서와 글)가 남아 있는 동안 그 자료에 남겨 두고, 이 몫도 서드파티 상한(`max_third_party_pages`) 안에서만 채우며 낮춘 출처 종류(포럼 등)는 세지 않습니다. 실패한 검색(429·5xx·시간 초과·JSON이 아닌 응답)은 다시 시도하지 않고 결과 없이 넘어가며, 실패 횟수를 PR 체크리스트와 실행 결과의 메모로 남깁니다(`WebResearcher.search_notes`). 결과는 모든 검색어의 i번째 결과를 i+1번째보다 먼저 고르므로, 기본값에서는 검색어마다 상위 두 결과(이미 가진 페이지는 건너뜀)가 들어옵니다. 계획 프롬프트는 검색어를 사용법(공식 문서), 내부 구조와 설계(논문, 설계 문서, 아키텍처 개요, 메인테이너의 심층 분석 글, 소스 해설), 운영 아키텍처와 연동(배포 패턴, 확장, 관측성, 장애 양상, 주변 시스템과의 인터페이스) 세 의도에 약 3분의 1씩 나누라고 지시하지만, 실제 배분은 모델이 정합니다. 참고 자료가 이미 설명한 내용은 다시 찾지 않습니다. 계획 단계와 관련성 판정이 보는 출처 요약(6,000자)은 참고 자료와 나머지 페이지가 각각 절반 이상을 쓸 수 있게 나눕니다. 계획 단계의 주제(없으면 관련성 판정의 주제)는 근거 엔진에 넘기는 주제이고, 가이드 제목은 근거 엔진의 개요가 정합니다. 개요와 분류는 제목 길이 기준으로 규칙 파일의 `seo_title_max_length`를 받습니다(`GuideSettings.title_max_length`, `TechGuideGenerator(title_max_length=…)`). 게시 단계에서 제목이 그 길이를 넘으면 분류 단계의 `seo_title`(기준 안일 때) 또는 낱말 경계에서 자른 제목(`domain/post_format.py::cut_title`)으로 바꿉니다(`application/use_cases/guide.py::guide_title`). 콜론 앞부분(`vLLM`)은 도구 이름일 뿐이므로 가이드 제목으로 쓰지 않습니다. 논문 글의 `seo_title`은 콜론 앞부분이 상한의 3분의 1 이상일 때만 그것을 쓰고, 아니면 단어 경계에서 자른 제목을 씁니다(`domain/post_format.py::shorten_title`).
4. 서드파티 페이지(블로그, 이전 버전 문서)에만 나오고 공식 페이지에는 없는 CLI 플래그·Python 인자(`gpu_memory_utilization=`)·메트릭 이름(`domain/guide/authority.py::third_party_identifiers`)은 집필 전에 같은 공식 문서(같은 호스트, 호환되는 버전)의 레퍼런스 페이지로 확인합니다(`TechGuideGenerator._add_reference` → `WebResearcher.add_official_reference`, 검색 1번, 2쪽까지. 검색 뒤에 식별자와 맞는 경로의 링크도 씁니다). 찾는 식별자 중 하나 이상을 미확인 검사와 같은 표기 규칙(`domain/guide/authority.py::mentions_any`)으로 담은 페이지만 말뭉치에 넣고 쪽수에 셉니다. 담지 않은 페이지(CLI 페이지 목록뿐인 색인 페이지 등)는 넣지 않고, 그 페이지의 레퍼런스 링크(같은 호스트, 호환되는 버전)를 같은 경로 순위로 후보 끝에 붙입니다. 가져오기는 쪽수 한도의 2배까지입니다. 검색 결과, 사용자 참고 자료와 레퍼런스 조회로 말뭉치에 들어온 페이지는 한 쪽마다 출처 라벨(official documentation, reference material, third-party, older docs version)과 URL을 INFO 로그로 남깁니다(`Added search page [third-party] https://…`).
5. 근거 장부 엔진이 가이드를 씁니다. 읽을 수 있는 페이지(300자 이상)마다 출처 문서를 만들고 권한별로 번호를 붙입니다(`application/use_cases/guide.py::guide_documents`: `src-D` 공식 문서, `src-R` 참고 자료, `src-W` 서드파티, `src-O` 이전 버전 문서). 저장소 페이지의 권한은 출처 기록이 정합니다(`domain/sources.py::SourceSet`), 페이지 머리·탐색·바닥글 안의 이미지, 크기가 1픽셀 이하로 선언된 이미지와 인라인 `data:` 이미지는 수집 단계에서 뺍니다(`adapters/documents/html.py::is_page_furniture`). 본문 이미지가 장식인지는 읽기 에이전트가 판단합니다. 읽기(역할 `read` = `tech_guide.synopsis_model_id`)는 문서와 참고 자료를 먼저 두고 최대 `max_sources_read`(기본 40)쪽을 페이지마다 Strands 에이전트 하나로 읽어 근거를 기록합니다(문서·참고 자료 24턴, 그 밖 10턴, 동시 4개). 기록은 서베이처럼 코드가 원문과 대조하고(4.3.1절 4단계), 공식 문서가 있으면 설정·코드 근거는 공식 문서에서만 받습니다(`domain/specs/guide.py::GUIDE_SPEC`의 `EvidencePolicy.authority_rules`, 적용은 `domain/post_spec.py::evidence_policy`). 읽기 한도를 넘어 읽지 않은 페이지는 PR 메모로 남습니다. 근거는 페이지 URL·내용·읽기 버전·모델·언어·권한별로 캐시합니다(4.5절). 개요(역할 `outline` = `writing_model_id`, effort high)는 여러 페이지가 말하는 같은 사실을 가장 권한이 높은 페이지 하나로 줄인 뒤, 근거 하나를 한 절에 가이드 순서(TL;DR, 개요·문제, 개념·구조, 사용, 운영, 선택 기준)로 배정하고, 절마다 가르칠 기능(`topics`)을 정해 한 기능은 한 절에서만 가르치게 합니다(최대 `max_sections`절, 기본 11). 근거가 한 SDK 언어에만 해당하면(`sdk`) 가이드의 코드 언어와 다를 때 개요에서 뺍니다. 코드가 순서와 배정을 검사해 두 번까지 다시 묻습니다(`domain/guide/evidence_guide.py::guide_outline_problems`). 절 집필(역할 `write` = `writing_model_id`, 콘텐츠 필터에 막히면 `synopsis_model_id`)과 검증·수정(역할 `evaluate` = `evaluation_model_id`)은 서베이와 같은 방식이고(4.3.1절 7–8단계), 코드 검사에 가이드 검사(`guide_draft_problems`)와, 공식 페이지에 없는 플래그·인자를 더합니다. 공식 문서가 설치하는 제품 패키지는 실행의 대상 버전(`SourceSet.target.release`, 시리즈는 그 최신 정식 릴리스) 릴리스의 소스를 PyPI에서 받아 메모리에서 읽기만 하고(`adapters/packages/pypi.py::package_source`, 실행하지 않음), 설치 확장도 같은 릴리스로 확인합니다. PyPI에 그 릴리스나 읽을 수 있는 파일이 없으면 최신 릴리스로 대신하지 않고 해당 검사를 건너뛰며 실행 메모를 남깁니다. `ast`로 모듈·이름·키워드 인자를 색인합니다(`domain/guide/sdk_index.py`). 가이드 코드의 import 경로·이름·키워드 인자를 이 색인과 대조하고, 절이 쓰는 정의의 실제 소스를 사실 확인·수정·글 전체 검토에 `sdk_source`로 보여 줍니다. 기본값·시그니처·반환값·정지 사유가 문서와 다르면 코드를 따릅니다. 그다음 가이드 전체를 읽는 순서로 한 번 검토하고(`application/post_engine.py::PostEngine.review_post`), TL;DR은 절을 다 쓴 뒤 그 내용으로 씁니다. 전체 분량은 `min_total_chars`–`max_total_chars`(기본 25,000–45,000자, 한국어 산문)입니다. 끝난 본문에 남은, 공식 페이지에 없는 플래그·메트릭, 제품 import 경로(제품 코드가 있으면 그 코드에 없는 모듈·이름·키워드 인자)와 PyPI에 없는 설치 확장(`[extra]`, 공식 문서가 설치하는 패키지를 PyPI에서 확인, `application/use_cases/guide.py::docs_packages`)은 종류마다 그 이름을 붙인 항목 하나로 PR 체크리스트에 올리고(`domain/guide/evidence_guide.py::IDENTIFIER_KINDS`, `identifier_notes`), 절의 "still has" 메모가 이미 알린 것은 다시 올리지 않으며, 내려받을 수 없는 그림은 뺍니다(`adapters/github/publisher.py::unservable`). 출처 목록은 본문이 인용한 페이지(공식 문서, 참고 자료, 서드파티, 이전 버전 문서 순)에 인용하지 않은 요청 페이지를 더한 것입니다(`application/use_cases/guide.py::_source_urls`).

출처 권한은 근거 엔진의 읽기·집필·검증 프롬프트가 공유합니다(`domain/prompts/guide_evidence.py::SOURCE_AUTHORITY`). 각 출처는 공식 문서(official), 참고 자료(reference), 서드파티(third_party), 이전 버전 문서(older_docs)로 표시됩니다(`domain/research.py::source_label`). 명령, 플래그, API 이름, 기본값, 설정 키, 환경 변수, 메트릭 이름, 버전·플랫폼 지원은 공식 문서가 정합니다. 참고 자료와 서드파티 페이지(논문, 설계 문서, 메인테이너 글, 엔지니어링 글, 소스 코드)는 개념, 내부 구조, 설계 이유, 장단점, 연동 패턴의 근거가 될 수 있고, 1차 자료가 일반 튜토리얼보다 우선하며, 업체 페이지는 그 제품 자체의 사실에만 근거가 됩니다. 현재 동작을 두고 공식 문서와 어긋나면 공식 문서가 이기고, 이전 버전 문서는 현재 동작을 정하지 않으며 그 문서에만 나오는 메커니즘은 그 버전의 설계로 씁니다. 참고 자료는 출처 목록에 항상 들어갑니다.

가이드 파이프라인(`application/use_cases/guide.py`)은 완성된 가이드를 `TechGuideGenerator.classify`로 분류해 블로그 주제 하나, 통제 태그(기본 하나로 가이드가 가르치는 주제, 맞는 것이 없으면 없음, 절 전체가 다루는 주제일 때만 둘째), 세부 태그, `seo_title` 후보, 검색 설명(`description`: 제품·기법 이름으로 시작하는 120–160자 평문)을 받고, `domain/post_format.py::build_post_meta`가 spec에 맞게 확정합니다. 분류는 개요가 아니라 완성된 본문의 헤딩과 문단 첫 문장으로 하므로 본문에 없는 내용을 태그로 달지 않습니다. 설명은 발행 검증과 같은 규칙(`domain/validation.py::description_problems`)으로 확인하고, 어기면 문제를 알려 한 번 다시 묻습니다. 그래도 어기면 PR 메모로 남기며, 마크업이 있거나 제목보다 길지 않은 설명은 비워 블로그가 첫 문단에서 만들게 합니다. 목차는 블로그 레이아웃이 만들므로 본문에 따로 넣지 않습니다. 문서 사이트 같은 남의 이미지는 블로그로 복사하지 않고 원본 링크로 두며, 검증 warning으로 PR 체크리스트에 올라갑니다(7장).

### 4.3 논문 서베이

서베이는 Lilian Weng의 블로그처럼 한 연구 주제의 주요 논문을 계보(lineage, 같은 접근을 공유하는 논문 묶음)별 시간순으로 엮고, 논문끼리의 관계와 통찰을 정리하는 글입니다. 두 단계로 나눕니다. `survey plan`이 사용자가 고칠 수 있는 계획 파일을 만들고, 사용자가 논문·계보를 고친 뒤 `survey write --plan <file>`이 그 파일로 글을 씁니다. 반드시 넣을 논문은 `--paper`로, 참고할 자료(블로그 글, 기존 서베이·리뷰 글, 논문 페이지)는 `--reference`로 줍니다. 참고 자료는 범위를 잡는 데 쓰이고 거기서 링크한 논문은 후보가 되지만, 필수 논문은 아닙니다. 계획 단계의 모델 호출은 범위와 선정 두 번(각각 최대 한 번의 수정 호출)이고, 사실(서지 정보, 인용 관계, 순위)은 API와 코드가, 의미 판단(계보, 선정, 역할)은 모델이 맡습니다. 쓰기 단계는 4.3.1절입니다.

`application/use_cases/survey_plan.py::plan_survey` 순서입니다.

1. **필수 논문**(`CandidateFinder.resolve_required`): `--paper`의 arXiv ID·URL은 DataCite에 등록된 arXiv DOI 레코드(`10.48550/arXiv.<id>`)에서, DOI는 OpenAlex에서 찾고, 같은 논문의 OpenAlex 레코드(arXiv DOI, 제목 검색)를 덧붙입니다. ID 형식이 틀리거나 색인이 모르는 논문은 `SurveyInputError`(rejected)이고, 색인 장애는 failed입니다.
2. **참고 자료**(`read_references`, `CandidateFinder.referenced_records`): `--reference` URL마다 한 번(같은 논문의 arXiv abs·pdf 링크와 arXiv DOI 링크, http·https 표기는 하나로) 가이드와 같은 `WebResearcher`로 하위 페이지 없이 읽습니다(SSRF 방지, arXiv 링크는 HTML 전문, 5.6·5.7절). arXiv 링크·doi.org 링크인 자료는 `paper`, 나머지는 `article`입니다(`domain/survey/plan.py::reference_kind`). 자료에서 논문을 코드로 뽑습니다(`cited_paper_ids`): 본문 영역(`<article>`/`<main>` 하나, 없으면 페이지 전체)의 링크(`PageContent.content_links`, 사이트 내비게이션 제외) 중 arXiv abs·pdf·html 링크와 doi.org 링크(arXiv DOI는 arXiv ID로), 본문 글의 `arXiv:<id>`를 계획 ID로 바꾸고 중복과 자료 자신의 논문을 뺍니다. `paper` 자료는 그 논문 자체도 넣습니다(읽지 못해도). arXiv·doi.org 링크만 논문으로 보며, 다른 호스트의 논문 페이지(`huggingface.co/papers/…` 등)는 해석하지 않으므로 후보가 되지 않습니다. 이 ID들은 arXiv ID면 DataCite(50개씩), 그 밖의 DOI면 OpenAlex(`doi:` OR 필터, 50개씩)에서 레코드를 받아 `reference:<자료 URL>`을 붙여 후보에 더합니다. 색인이 모르거나 조회가 실패한 논문은 빠지고(실패는 다른 후보 조회처럼 `notes`), 링크된 논문 수와 찾은 수는 `sources`에 남습니다. 읽지 못한 자료는 실패가 아니라 `notes`에 남기고 계속합니다.
3. **범위**(`SurveyScopePrompt`, `survey.scope_model_id`): 주제, 사용자 연도 범위, 필수 논문 제목, 읽은 참고 자료의 발췌(`reference_excerpts`: 주제와 관련 큰 부분을 자료마다 같은 몫으로 모두 8,000자 안, `(reference material)` 표시. 프롬프트 태그는 모두 무력화, `domain/prompt_safety.py::neutralize_prompt_tags`)를 받아 `<scope>` 안의 JSON 하나로 다듬은 주제 서술, 계보 2–6개(`id`, 이름, 한 줄 설명), 검색어 4–8개, 모델이 기억하는 주요 논문 제목 최대 10개(landmarks)를 돌려줍니다. `domain/survey/plan.py::SurveyScope`가 검증하고, 형식이 틀리면 문제 목록과 함께 한 번 다시 묻습니다. 랜드마크 제목은 검색어로만 쓰며, 색인에서 제목이 일치하는(`domain/titles.py::titles_match`) 레코드만 후보가 됩니다.
4. **후보 수집**(`CandidateFinder.gather`): 필수 논문과 참고 자료 논문의 레코드에 더해, 검색어마다 OpenAlex `search`(사용자 연도 범위로 필터)와 arXiv API(검색어의 모든 단어를 `all:`로 AND)에서 25건씩 받습니다. 랜드마크는 OpenAlex 제목 검색으로 찾고, arXiv ID가 있는 일치 레코드가 없을 때만 arXiv `ti:` 검색을 합니다. OpenAlex만 돌려준 arXiv ID는 DataCite에서 arXiv 메타데이터(제목, 저자, 초록, v1 제출일)를 50개씩 받아 확인합니다. OpenAlex는 일부 arXiv ID를 다른 논문 제목에 붙여 두기 때문입니다(실측: PPO `1707.06347`, InstructGPT `2203.02155`, Llama 2). 그래서 arXiv 레코드를 얻지 못한 arXiv ID(틀린 ID이거나 그 묶음의 조회 실패)의 레코드는 OpenAlex 메타데이터로 남기지 않고 빼며(필수 논문의 레코드는 arXiv ID만 뗌), 그 ID들을 계획의 `notes`에 적습니다. 조회가 모두 실패하면 `CandidateSearchError`(failed, 다시 실행)입니다. `SEMANTIC_SCHOLAR_API_KEY`가 있으면 마지막에 모든 후보를 배치 요청(100개씩. API는 500개까지 받지만 참고문헌을 담은 500개 응답은 30초 제한 시간을 넘길 수 있음)으로 보내 인용 수, 학회명, 참고문헌을 더합니다.
5. **병합**(`domain/survey/plan.py::merge_records`): arXiv ID, DOI, OpenAlex ID 중 하나가 같거나 제목이 일치하는 레코드는 한 논문이며, 한 레코드가 여러 논문과 맞으면 그 논문들을 합칩니다. 서로 다른 arXiv ID 두 개가 한 논문에 들어가는 병합은 하지 않습니다. 후보 ID는 arXiv ID(버전 없음), 없으면 DOI(소문자)입니다. 둘 다 없는 후보(OpenAlex 저작뿐)는 쓰기 단계가 서지 정보를 찾을 수 없으므로 풀에서 빼고 그 수를 `notes`에 적습니다. 제목·저자·초록·날짜는 arXiv 레코드(arXiv 검색, DataCite)가 우선이고(학회 레코드의 날짜는 `YYYY-01-01`인 경우가 많음), 학회명은 Semantic Scholar, OpenAlex의 첫 학회·저널 유형 위치(저장소·기관·총서 제외), `arXiv` 순서이며, 모두 `domain/venues.py::venue_name`으로 정규화합니다(주요 학회는 짧은 이름, 학회가 아닌 이름은 버림). 참고 문헌 목록도 같은 규칙(`reference_venue`)으로 학회명을 씁니다. 인용 수는 OpenAlex 레코드 중 최댓값과 Semantic Scholar 값 중 큰 값입니다. OpenAlex의 arXiv 레코드 초록은 쓰지 않습니다(5.4절과 같은 이유).
6. **간선과 순위**(`citation_edges`, `rank_candidates`): 후보 A의 참고문헌(OpenAlex ID, Semantic Scholar의 arXiv ID·DOI)이 후보 B의 키와 같으면 A→B 간선입니다. 여러 후보가 가진 키(병합하지 않은 두 arXiv 논문이 공유한 DOI)는 어느 쪽도 가리키지 않습니다. 사용자 연도 범위 밖이거나 연도를 모르는 후보는 빼고(필수 논문은 남김), 주제 근거(풀 안의 피인용 수 + 그 논문을 찾은 서로 다른 검색어 수) 내림차순, 그 논문이거나 그 논문을 링크한 서로 다른 참고 자료 수 내림차순, 발표 후 연간 인용 수 내림차순, ID 순으로 정렬합니다. 참고 자료는 주제와 무관한 논문(LoRA 같은 기반 기법, 언어 모델 보고서)도 링크하므로 주제 근거가 아니라 같은 주제 근거 사이의 순서만 정합니다. 선정 호출의 후보 목록은 필수 논문과 랜드마크 제목과 일치한 후보를 먼저 넣고 나머지를 순위대로 채운 `candidate_pool`개(기본 60)입니다. 참고 자료 논문은 따로 자리를 받지 않고 순위로만 들어갑니다. 연도 범위는 사용자 범위만 씁니다.
7. **선정**(`SurveySelectionPrompt`, `survey.selection_model_id`, adaptive thinking): 후보마다 ID, 제목, 연도, 학회, 인용 수와 연간 인용 수, 풀 안의 피인용 수, 그 후보를 찾은 검색어 수, 필수(`[REQUIRED]`)·랜드마크(`[LANDMARK]`)·참고 자료(`[REFERENCED by N]`, N은 그 논문이거나 링크한 자료 수) 표시, 초록 앞 400자를 보고 `[min_papers, max_papers]`(기본 6–25) 안에서 논문 수를 주제의 폭과 풀에 맞게 정해 이유를 적고, 논문마다 계보·역할(`core`·`supporting`)·한 줄 이유를, 제외한 주요 후보 최대 10개와 이유를 돌려줍니다. 계보는 합치거나 이름을 바꾸거나 새로 만들 수 있습니다. `check_selection`이 후보 목록에 없는 논문 ID, 중복, 빠진 필수 논문, 범위를 벗어난 논문 수, 핵심(`core`) 논문이 하나도 없는 선정, 모르는 계보, 중복 계보 ID를 모두 찾아 한 번 다시 묻고, 그래도 쓸 수 없으면 `SurveyPlanError`(failed)입니다. 후보 목록이 `min_papers`보다 작으면 하한은 목록 크기입니다. 제외 목록의 후보 목록 밖 ID는 다시 물을 문제가 아니므로 `build_plan`이 빼고 `notes`에 적습니다.
8. **계획 파일**(`build_plan`, `save_plan`): 논문은 날짜순(날짜 없는 논문은 끝)이고, 간선은 선정한 논문 사이의 것만, 계보는 논문이 하나 이상 있는 것만 남깁니다. `papers/survey-<slug>/plan.json`(slug는 사용자 주제로 만들어 같은 요청은 같은 위치. slug가 버리는 한글 같은 비ASCII 글자가 주제에 있으면 주제의 SHA-1 앞 8자를 붙여 `LLM 선호 최적화`와 `LLM 추론 최적화`가 같은 위치를 쓰지 않음)에 저장하며, 내용이 다른 파일이 이미 있으면(손으로 고친 계획일 수 있음) `plan.<UTC 시각>.json`으로 옮겨 둡니다. 버킷이 있으면 `s3://<bucket>/<s3_prefix>/surveys/<slug>/plan.json`에도 올리며(`upload_plan`), 내용이 다른 S3 계획이 이미 있으면 `plan-<sha256 앞 16자>.json`(`survey write --remote`가 올리는 계획과 같은 이름 규칙)으로 남겨 둡니다. 결과의 `title`은 다듬은 주제, `plan_path`(로컬 실행만)·`s3_uri`는 계획 파일, `warnings`는 계획의 `notes`입니다.

API 호출 정책입니다. OpenAlex·DataCite·Semantic Scholar는 `adapters/scholarly/metadata.py::_get_json`(공급자별 속도 제한, 429에 `Retry-After`만큼 기다린 뒤 한 번 재시도(Semantic Scholar는 `Retry-After`가 없으면 5초부터 두 배씩 늘려 최대 네 번), 60초를 넘는 대기는 할당량 소진)을, arXiv는 `ArxivHandler.search`(프로세스 전역 3초 간격, 한 번 시도)를 씁니다. 재시도는 이 한 계층만 합니다. 후보 수집에서 실패한 호출(전송·HTTP 오류, JSON이 아닌 200 응답)은 건너뛰고 계획의 `notes`에 남기며, 할당량이 소진됐거나 연속 두 번 실패한 공급자(arXiv의 429는 몇 분씩 이어짐)는 그 실행 동안 부르지 않습니다. 주제 검색(검색어·랜드마크)이 하나도 답하지 않으면 필수 논문이 있어도 `CandidateSearchError`(failed), 범위 안 후보가 하나도 없으면 `SurveyInputError`(rejected)입니다. 그 밖의 예외(프로그램 오류)는 그대로 올라갑니다. 필수 논문 조회 실패는 건너뛰지 않습니다.

OpenAlex는 arXiv 시대 ML 논문의 인용 수를 크게 적게 세고(실측: DPO의 arXiv 레코드 293회, 학회 레코드 460회) 프리프린트와 NeurIPS·ACL 레코드의 참고문헌이 대부분 비어 있어, Semantic Scholar 키가 없으면 간선이 적고 순위가 검색어 수와 OpenAlex 인용 수에 기댑니다. 이때는 계획의 `notes`에 그 사실을 남깁니다. 후보의 참고문헌과 인용 저작을 한 단계 더 넣는 인용 확장은 하지 않습니다(간선은 검색으로 모은 후보 사이에서만 셉니다). 실측에서 확장한 저작은 대부분 범용 고피인용 저작이나 다른 분야의 저작이어서 검색으로 찾은 후보를 후보 목록에서 밀어냈기 때문입니다.

토큰 예산은 `survey.max_total_tokens`(기본 30만)의 소프트 상한입니다. 넘으면 수정 호출을 하지 않고, 하드 상한(8.3절)을 넘으면 다음 호출 전에 중단합니다.

계획 파일(`domain/survey/plan.py::SurveyPlan`, `extra="forbid"`)의 형식입니다. 내용은 영어이며(사용자가 고치는 작업 문서이고, 글은 쓰기 단계가 출력 언어로 씀), 사용자가 논문을 빼거나 더하거나 계보를 옮기고 이름을 바꿔도 되고, 쓰기 단계가 다시 검증합니다. 파일을 읽을 때의 검증(`SurveyPlan`)은 논문 ID·계보 ID 중복, 모르는 계보, 논문 없는 계보, 계획에 없는 논문을 가리키는 간선, 핵심(`core`) 논문이 없는 계획을 거부합니다.

| 필드 | 내용 |
| --- | --- |
| `schema_version`, `generator`, `created_at` | `3`, `scholar-lens survey-plan/3`, UTC 생성 시각. 버전 2 계획은 `references` 없이, 버전 1 계획은 URL 문자열이던 `references`를 아래 형식으로 바꿔(http(s) URL이 아닌 값은 버림) 읽습니다(`upgrade_plan_data`) |
| `topic`, `scope`, `time_range` | 사용자 주제, 다듬은 주제 서술, `{since, until}`(사용자 범위, 열린 쪽은 `null`) |
| `paper_count_reason` | 논문 수를 그렇게 정한 이유 |
| `lineages[]` | `id`(소문자·숫자·하이픈), `name`, `description` |
| `papers[]` | `id`(arXiv ID 또는 DOI), `title`, `authors`(앞 3명 + `et al.`), `year`, `date`(ISO), `venue`, `citation_count`, `url`(arXiv 초록 또는 doi.org), `lineage`, `role`(`core`·`supporting`), `reason`. 날짜순 |
| `edges[]` | `{"from": 인용한 논문, "to": 인용된 논문}`, 선정한 논문 사이만 |
| `excluded[]` | 제외한 주요 후보 최대 10개: `id`, `title`, `year`, `reason` |
| `references[]` | 사용자 참고 자료: `url`, `title`(읽은 페이지 제목, 못 읽었으면 빈 값), `kind`(`paper`·`article`, 손으로 더할 때 빼면 URL로 정함). `paper` 자료는 계획 단계의 후보였을 뿐이고(선정됐으면 `papers[]`에 있음), `article` 자료는 쓰기 단계가 다시 읽습니다 |
| `sources`, `notes` | 공급자별 요청·실패 수, 품질 메모(인용 수 과소 집계, 실패한 호출, 확인하지 못한 arXiv ID, 뺀 후보 수) |

#### 4.3.1 쓰기 단계

`application/use_cases/survey_write.py::run_survey_write` 순서입니다. 블로그 글 규칙(`RunContext.require_conventions`, 6.1)에 `resources.github.survey_category`(기본 `Paper Surveys`) 유형이 없으면 모델을 부르기 전에 실패합니다. 블로그 규칙에서 이 유형은 `paper`가 아니므로 `paper_author`·`paper_doi`·`subtitle`이 없습니다. 글은 근거 장부 엔진(`application/use_cases/survey_write.py::write_survey_with_evidence` → `application/survey_engine.py::EvidenceSurveyEngine`)이 씁니다. 설계 배경은 `docs/history/redesign.md` 3장, 평가 결과는 `eval/RESULTS.md` 2절입니다.

1. **계획 재검증**(`load_plan`, `domain/survey/post.py::normalize_plan_data`): 계획 파일(로컬 또는 같은 버킷의 S3)을 JSON으로 읽고, 논문 ID를 계획 ID로 정규화하고(arXiv URL·doi.org 링크 → 버전 없는 arXiv ID·DOI), 빠진 논문을 가리키는 간선과 논문이 없어진 계보는 버리고 메모로 남깁니다. 제목이나 URL이 없는 논문(손으로 더한 논문)은 `id`, `lineage`, `role`만 있으면 되고, arXiv ID는 DataCite, DOI는 OpenAlex(그 논문에 arXiv ID가 있으면 초록은 DataCite의 arXiv 초록)에서 채웁니다(`PaperIndex`, `fill_metadata`). URL은 색인 레코드가 아니라 ID로 만듭니다(`domain/ids.py::paper_url`: arXiv 초록 페이지, 그 밖에는 `doi.org`). 그다음 `SurveyPlan`으로 검증하고 논문을 날짜순(날짜 없는 논문은 끝)으로 다시 정렬합니다. 논문의 `url`은 그 ID를 가리켜야 합니다(`PlanPaper`, `paper_link_key`로 비교하므로 arXiv PDF·버전·arXiv DOI 표기는 허용). 편집하다 한 ID에 다른 논문의 제목·URL이 붙으면 사용자가 어느 논문을 뜻했는지 코드가 알 수 없으므로 고치지 않고 거부하며, 오류는 그 논문의 ID·제목·URL과 고칠 방법(ID의 URL로 바꾸거나, 제목과 URL을 지워 색인에서 다시 채우기)을 알립니다. 색인이 모르는 논문, JSON이 아닌 파일, 스키마 위반(모르는 계보, 잘못된 역할, ID와 다른 논문을 가리키는 URL 등)은 `SurveyInputError`(rejected)입니다.
2. **참고 자료 글**(`read_references`): 계획의 `article` 자료를 계획 단계처럼 다시 읽습니다(캐시하지 않음, `paper` 자료는 읽지 않음). 읽지 못한 글은 빠지고 PR 메모로 남습니다. 읽은 글의 발췌(`reference_excerpts`, 주제와 관련 큰 부분, 모두 8,000자 안)는 개요와 분야를 짜는 절(도입, 교차, 통찰)에 설명 자료로 줍니다.
3. **원문**(`adapters/scholarly/survey_documents.py::PaperDocuments`): 논문마다 arXiv HTML(절, LaTeX, 그림)을 읽고, 없으면 PDF(arXiv, DOI면 OpenAlex의 오픈 액세스 사본, 앞 40쪽 텍스트), 그것도 없으면 색인의 초록을 씁니다. 보조 논문도 같은 순서로 읽습니다. 핵심 논문을 초록으로만 읽으면 PR 메모가 남습니다.
4. **읽기**(`read`, 모델 역할 `read` = `survey.card_model_id`): 논문마다 Strands 에이전트 하나가 절 목록을 보고 `read_section`·`search_source`로 필요한 절을 읽으며 `record_evidence`로 근거를 기록합니다(동시 4개, 핵심 논문 30턴·보조 논문 12턴, 논문당 60만 토큰 한도). 기록은 도구 안에서 코드가 검사하고(`domain/evidence.py::evidence_problems`) 통과하지 못하면 이유와 함께 거부되어 에이전트가 고칩니다. 인용문이 그 절에 글자 그대로 있어야 하고(공백 정규화, 대소문자 무시), 주장·표 칸의 모든 수치가 인용문에 있어야 하며, 수치 근거는 범위(모델·벤치마크·설정·지표)가 있어야 하고, 수식은 원문 LaTeX여야 하고, 그림은 원문 그림 목록에 있어야 합니다. 근거는 논문·원문 내용·읽기 버전(`READER_VERSION`)·모델·언어·역할·원문 종류별로 캐시합니다(4.5절). 프롬프트 문구 변경은 캐시를 무효화하지 않습니다.
5. **개요**(`outline`, 역할 `outline` = `survey.outline_model_id`, adaptive thinking): 근거 장부 전체를 보고 절마다 주장형 제목, 논지, 독자 질문, 깊이, 근거 ID를 정합니다. `domain/survey/evidence_post.py::outline_problems`가 절 순서(도입, 계보별 한 절, 교차, 비교 하나, 통찰 하나, 선택적 결론), 근거 하나는 한 절만, 계보 절은 그 계보의 논문만, 핵심 논문 근거 2개·보조 논문 1개 이상(절과 그 논문의 표 행을 합쳐 한 번씩 셈. 핵심 논문은 표가 담지 못하는 근거가 있으면 계보 절에도 하나 이상), 표·연표·짧은 이름 누락을 검사해 두 번까지 다시 묻습니다. 비교표는 수치가 있는 명사구 칸만 보이고, 같은 사실로 합친 근거는 표에 보일 수 있는 사본을 쓰며, 표가 보인 결과·한계는 절에서 빼고 표가 보이지 못한 근거는 그 논문의 계보 절로 돌려보냅니다(`repair_outline`).
6. **길이**(`domain/survey/evidence_post.py::section_targets`): `lineage` 절은 논문 몫의 합(`chars_per_core_paper` 3,000, `chars_per_supporting_paper` 800), 다른 절은 깊이별 크기(`domain/lengths.py::DEPTH_CHARS`: deep 5,000, standard 2,500, brief 1,000)이고, 합계가 `[min_total_chars, max_total_chars]`(20,000–70,000) 밖이면 모든 절을 같은 비율로 맞춥니다. 단위는 한국어 산문 글자 수(공백 포함, 코드 블록·표·이미지 제외)이며 다른 언어는 2.5배입니다.
7. **절 집필**(역할 `write` = `survey.writing_model_id`, Bedrock 콘텐츠 필터에 거듭 막히면 `card_model_id`): 절은 자기 근거, 앞 절 근거 목록(다시 쓰지 않고 내용으로 가리킬 것), 용어집 상태, 직전 절 끝을 받고, 사실을 말하는 문장마다 `[[E12]]` 표시를 붙입니다(글쓴이의 예시 문장은 `[[EX]]`, 4.5절).
8. **검증과 수정**: 코드 검사(`domain/evidence_draft.py::section_problems`: 제목, 모르는·다른 절 근거, 근거 없는 수치, 인용 근거에 없는 수치, 앞 절이 같은 근거로 이미 말한 수치(근거 항목이 직접 말하는 수치를 (수치, 근거 ID)로 셈, `cited_numbers`), 작성 과정을 드러내는 메타 문장, 배정된 그림 누락·배정 안 된 그림), 문장별 주장 대조(역할 `evaluate` = `survey.evaluation_model_id`, 근거 인용문 기준 supported·unsupported·wrong), 첫 회차의 루브릭 검토(위치가 붙은 깊이·흐름·친절함·문체 문제)를 모아, 지목된 문장만 고치는 수정 호출을 최대 두 번 합니다. 구조를 잃거나(`structure_lost`) 코드 문제가 늘면 수정본을 버립니다. 그 뒤에도 근거가 뒷받침하지 않는 문장은 지우고 PR 메모에 남깁니다.
9. **조립**: 도입 뒤에 연표(연도, 짧은 이름, 계보 짧은 이름, 핵심 아이디어), 비교 절 뒤에 비교표(핵심 논문의 수치 근거 최대 2개와 범위, 한계 근거. 빈 칸은 "정량 수치 없음"·"논문이 밝힌 한계 없음")를 코드로 붙이고, `[[E…]]`를 그 근거 논문의 `[@id]`로 바꿉니다. 그림은 근거의 URL과 캡션으로 출처 줄을 붙입니다.
10. **렌더링과 마무리**(`survey_body`): `[@<paper id>]` 키를 `([Rafailov et al., 2023](논문 URL))` 링크로 바꾸고(코드 안은 그대로, 모르는 키는 지우고 메모), 근거 장부의 그림이 아닌 이미지와 내려받을 수 없는 그림(`adapters/github/publisher.py::unservable`)을 지우고, 그림마다 바로 아래에 출처 줄(`*출처: [저자 et al., 연도](URL)*`)을 넣습니다. 마무리 호출(`SurveyFinalizationPrompt`, `survey.outline_model_id`)이 블로그 주제, 통제 태그, 세부 태그, 검색 설명을 정하고, 설명은 `description_problems`(평문, 120–160자, 본문에 있는 수치만)로 확인해 한 번 다시 묻고, 그래도 검증이 거부할 설명(마크업, 제목보다 짧음)이면 넣지 않아 블로그가 첫 문단에서 만듭니다. front matter는 `categories: ["Paper Surveys", <주제>]`, 표지는 `cover_for`, 태그는 `build_post_meta`가 정하고, 끝에 `- - -`와 `### References`(`Authors (year). Title` 링크, 날짜순)를 붙이고, 읽은 참고 자료 글이 있으면 그 뒤에 `### 참고 자료`(한국어, 그 밖에는 `### Further reading`)와 `* [제목](URL)` 목록을 붙입니다(`domain/survey/post.py::further_reading`, 제목은 계획의 `title`, 없으면 페이지 제목). 마지막에 `### 조사 방법`(한국어, 그 밖에는 `### How the papers were chosen`)을 붙여 계획 작성일(UTC), 대상 기간, 논문·계보 수, 선정 단계에서 제외한 주요 후보의 제목(한 줄에 한 편씩 둥근 따옴표 안에. 계획의 논문 목록에 다시 들어간 후보는 논문 ID로 가려 빼고, 논문 ID가 아닌 손 편집 ID는 제목이 거의 같을 때만 빼며 오류 없이 적음. 제목이 빈 항목과 중복은 적지 않고, 손으로 늘린 목록은 `MAX_EXCLUDED`편 뒤를 "외 N편"으로 셈. `title`은 계획 형식상 필수)을 적습니다(`survey_method`, 모델 호출 없음). 선정 단계는 제외한 후보를 최대 `MAX_EXCLUDED`편만 기록하므로 이 목록은 제외한 후보 전체가 아닙니다. 검색한 색인은 계획에 구조화된 기록이 없어 적지 않습니다(`sources`의 요청 집계에는 메타데이터·인용 조회 색인도 섞임). 제외 이유는 영어라 계획에만 둡니다. 논문 그림은 arXiv 그림이므로 발행 단계가 블로그로 복사합니다(7장).
11. **발행**: 검증 종류는 `survey`이고(6.3), 브랜치는 `<branch_prefix>/survey-<주제 slug>`(계획의 주제로 정하므로 같은 계획을 다시 쓰면 같은 브랜치와 PR), 첫 글 파일은 제목 slug입니다. front matter의 날짜는 계획의 `created_at`입니다. 개요 호출이 다른 제목을 고르면, 열린 PR에서는 이전 파일을 예전 사본으로 지우고, 이미 병합된 글은 이 브랜치가 게시한 글로 찾아 그 파일 이름, 날짜, 주제를 그대로 씁니다(7장). PR 체크리스트에는 계획 재검증 메모, 초록만 읽은 핵심 논문, 원문이나 근거가 없어 빠진 논문, 읽지 못한 참고 자료 글, 근거가 뒷받침하지 않아 지운 문장, 뺀 그림이 들어갑니다.

비용 상한은 `survey.write_max_cost_usd`(기본 $60)입니다. 호출마다 추정 비용을 검사해 넘으면 `TokenBudgetExceeded`로 중단합니다(`adapters/bedrock/usage.py::TokenUsageTracker._count`, 8.3절).

모델 호출은 `adapters/bedrock/strands_models.py::StrandsLanguageModel`(Strands `BedrockModel`, 종류별 응용 추론 프로필, botocore 재시도 1회와 응답 스트림 안의 스로틀까지 다루는 Strands 재시도 최대 3회(시도당 요청 최대 6번), 콘텐츠 필터에 막힌 답은 같은 모델로 두 번 더, 사고 없이 한 번, 역할의 대체 모델로 한 번 더 시도, 시스템 프롬프트·도구·대화 캐시)이 하고, 호출마다 단계(`read`, `outline`, `draft`, `verify`, `review`, `fix`) 사용량을 `TokenUsageTracker.record`로 남깁니다. 평가 실행은 `SCHOLAR_LENS_CONFIG`로 다른 설정 파일을 지정합니다.

### 4.4 리뷰·요약의 엔진

리뷰와 요약은 sections 엔진만 씁니다(3장, 4.1절, ADR 0005). 근거 장부 엔진으로 리뷰·요약을 쓰던 경로(`explanation.engine: evidence`, `summary.engine: evidence`)는 2026-12-17에 없앴습니다. 블라인드 비교 14쌍에서 모두 졌고(`eval/RESULTS.md` 8–9절), 그 경로로 게시한 글이 없었으며, 그림 분석이 실행마다 새로 만들어져 재개도 되지 않았습니다. 예전 설정의 `engine`, `reader_model_id`, `min_total_chars`, `max_total_chars`, `chars_per_reader`는 경고를 남기고 무시합니다(`configs/config.py::_RETIRED_PAPER_ENGINE_KEYS`). 대기열에 남은 요청의 `"engine": "sections"`는 경고와 함께 버리고, `"engine": "evidence"`는 이유를 밝혀 거부합니다(`domain/jobs.py::JobRequest._drop_legacy_engine`).

유스케이스(`application/use_cases/paper.py::run_paper`)는 논문을 읽고(리뷰만 인용 요약과 코드 색인을 만듦, `bootstrap.py::PaperToolkit.inputs`) `SectionsWriter` 포트로 리뷰나 요약을 받아 `domain/post_format.py`로 조립합니다. 내려받을 수 없는 원격 그림은 쓰기 전에 논문의 그림 목록과 본문의 그림 표지에서 빼고 메모로 남깁니다(`application/use_cases/paper.py::servable_paper`, 확인은 `adapters/github/publisher.py::unservable`이 4개씩, 일시적 오류는 다시 시도, 순서가 온 뒤 180초 안에 확인하지 못한 그림도 뺌). sections 엔진은 단계를 저장하지 않으므로 `--fresh`는 리뷰·요약에 효과가 없고, 그렇게 PR 메모로 알립니다.

추정 비용 상한은 `explanation.max_cost_usd`(기본 $40)·`summary.max_cost_usd`(기본 $12)이고, sections 엔진이 쓰기 호출마다 `max_total_tokens`와 함께 확인합니다(8.3절).

### 4.5 근거 장부 엔진 공통

가이드(4.2절 5단계)와 서베이 쓰기(4.3.1절)는 같은 핵심(`application/evidence_writer.py::EvidenceWriter`)을 씁니다. 읽기 에이전트의 기록을 코드가 원문과 대조하고(`domain/evidence.py::evidence_problems`), 절은 자기 근거로 쓰고, 코드 검사·주장 대조·검토로 문제를 모아 지목된 문장만 고칩니다(`verify_and_fix`). 각 엔진은 개요와 프롬프트(`domain/prompts/guide_evidence.py`, `domain/prompts/survey_evidence.py`)만 따로 둡니다.

**역할과 effort.** 네 역할(`read`, `outline`, `write`, `evaluate`)은 `adapters/bedrock/role_models.py::role_model`로 만들고, 응용 추론 프로필이 배포되어 있으면 그 프로필로 호출합니다(10장 비용 할당). 개요 역할은 가이드·서베이 모두 effort `high`를 쓰고(`bootstrap.py::GuideToolkit`, `SurveyWriteToolkit`), 나머지 역할은 해당 섹션의 `thinking_effort`를 씁니다.

**인용 표시.** 사실을 말하는 문장은 끝에 근거 ID를 `[[E12]]`(여럿이면 `[[E12, E15]]`)로 붙입니다. 글쓴이가 만든 예시(가상의 입력, 가정한 수치)는 그렇다고 문장에 밝히고 근거 ID 대신 `[[EX]]`로 끝내며(`domain/prompts/rules.py::ILLUSTRATION_MARK`), 코드 검사는 이 문장의 수치를 근거와 대조하지 않습니다(`domain/evidence_draft.py::EXAMPLE_MARK`). 같은 규칙 블록을 검토·수정 프롬프트도 받아 `[[EX]]`를 자리표시로 지적하지 않습니다. 대상의 결과·기본값·측정값을 `[[EX]]` 문장에 쓰면 안 되며, 주장 대조는 근거가 주지 않은 결과·기본값·동작을 말하는 `[[EX]]` 문장을 근거 없음으로 봅니다. 두 표시는 게시 전에 코드가 지웁니다(서베이는 `[[E…]]`를 인용 키로 바꿈, 4.3.1절 9단계).

**가이드 출처 ID.** 가이드의 출처 문서는 권한별 접두어와 번호를 받습니다(`application/use_cases/guide.py::_PREFIX`, 접두어 `domain/guide/evidence_guide.py::SOURCE_ID_PREFIX`): 공식 문서 `src-D1`, 참고 자료 `src-R1`, 서드파티 `src-W1`, 이전 버전 문서 `src-O1`. 서베이의 출처 ID는 계획의 논문 ID입니다.

**의미 판단은 프롬프트가.** 문장이 글 자신의 입력이나 작성 과정을 말하는지(근거, 제공 자료, 표 값의 출처, "문서에 따르면"), 출처가 무엇을 말하지 않는다는 부재 주장, 앞 절에 없는 내용을 가리키는 문장은 정규식으로 찾지 않습니다. 한국어 문장형 제목은 끝말이 서술어 어미인지로 코드가 찾고(`domain/markdown/lint.py::sentence_headings`, 기본형 동사처럼 명사와 구분되지 않는 끝은 검토 프롬프트에 맡깁니다), 개요 제목이 문장이면 다시 묻되 실행을 막지는 않고 PR 메모로 남깁니다. 부재 주장과 `[[EX]]` 문장의 범위는 주장 대조 프롬프트(`domain/prompts/rules.py::CLAIM_SCOPE`)가, 자기 지칭(`sources`)·문장형 제목과 반복 문형(`style`)·근거 없는 앞 절 참조(`flow`)는 검토 프롬프트(`SELF_REFERENCE_CHECKS`)가 판단합니다. 코드는 수치, 근거 ID, 절 배정, 그림, 구조처럼 결정적으로 확인할 수 있는 것만 검사합니다(`domain/evidence_draft.py`).

**근거 캐시.** 읽기 결과는 출처 문서마다 JSON으로 저장하고 다음 실행이 재사용합니다(`adapters/scholarly/survey_documents.py::EvidenceTextStore`). 로컬 파일이 먼저이고, 없으면 S3를 읽으며, 새로 읽은 근거는 두 곳에 모두 씁니다. 키는 각 엔진의 `_cache_key`가 정합니다.

| 엔진 | 로컬 | S3 | 키에 들어가는 값 |
| --- | --- | --- | --- |
| 가이드 | `papers/guide-evidence/evidence/<URL 해시>-<텍스트 해시>/…` | `<prefix>/guides/evidence/…` | 페이지 URL의 SHA-256 앞 16자, 텍스트 SHA-256 앞 12자, `GUIDE_READER_VERSION`, 읽기 모델, 언어, 출처 권한 |
| 서베이 | `papers/survey-evidence/evidence/<논문 ID>/…` | `<prefix>/surveys/evidence/<논문 ID>/…` | 원문 텍스트의 SHA-256 앞 12자, `READER_VERSION`, 읽기 모델, 언어, 역할(`core`·`supporting`), 원문 종류 |

원문이 바뀌거나 읽기 버전·모델·언어가 바뀌면 키가 달라져 다시 읽습니다. 캐시를 쓸 때도 각 근거를 오늘의 검사로 다시 확인해(`application/evidence_writer.py::cached_evidence`) 통과하지 못한 근거는 버리고, 읽을 수 없는 캐시이거나 하나도 통과하지 못하면 그 문서를 다시 읽습니다. 프롬프트 문구만 바꿔서는 캐시가 무효화되지 않습니다. 대신 `tests/unit/test_reader_versions.py`가 각 읽기 버전을 읽기 시스템 프롬프트(`READER_SYSTEM`)와 근거 스키마(`Evidence`)의 해시에 묶어 두므로, 둘 중 하나를 바꾸면 테스트가 실패하고 버전을 올릴지 정해야 합니다. 읽기 요청문과 후속 요청(`evidence_writer.py`)은 묶여 있지 않으니 바꿀 때 직접 판단합니다. 한 실행 동안 캐시를 읽지 않으려면 `--fresh`를 씁니다(새로 읽은 근거는 그대로 저장하며, 단계별 checkpoint도 함께 무시함, 2.4절). 로컬 경로는 저장소 루트 기준이고, AWS 안에서는 `/tmp/papers/…`(`bootstrap.py::ROOT_DIR`)라 Batch 실행마다 비어 있으므로 Batch에서는 S3 사본을 읽습니다. 같은 저장소의 `checkpoints/` 영역에 엔진의 단계별 checkpoint가 있습니다(2.4절).

**문장 검사와 수정.** 사실 확인은 문장마다 `supported`·`unsupported`·`wrong`·`about_sources` 중 하나로 판정합니다. `about_sources`는 주제 대신 작성자가 받은 자료를 말하는 문장("이 근거에서 따로 설명되지 않습니다")이고, `wrong`처럼 먼저 고치게 한 뒤 남으면 코드가 지웁니다(`application/evidence_writer.py::_removable`). 수정 단계는 구조화 응답(`FixedSection`: `section`, `notes`)으로 받아 `section`만 쓰므로 작성자의 수정 메모가 본문에 섞이지 않습니다. 여러 읽기 에이전트가 같은 논문의 같은 수치·코드를 같은 범위로 기록했거나 같은 그림을 두 번 기록하면 개요에는 한 번만 보입니다(`domain/evidence.py::duplicate_evidence`). 표현만 다른 같은 사실은 개요 모델이 `same_facts`로 묶어 알리고, 코드가 묶음마다 가장 권위 있는·앞선 근거 하나만 남깁니다. 수치·코드가 서로 다른 근거가 섞인 묶음은 받지 않습니다(`same_fact_duplicates`). 근거를 공유하는 묶음은 하나의 사실로 합칩니다(`[[E1, E3], [E3, E2]]`는 셋이 한 사실). 서베이는 묶음을 논문과 근거 종류별로 나눈 뒤 합쳐, 한 논문의 사실을 다른 논문의 근거로 바꾸지 않습니다(`application/survey_engine.py::same_fact_groups`). 가이드는 Python 코드 블록을 읽는 순서대로 표준 라이브러리 `ast`·`symtable`로 검사합니다(`domain/program.py::python_code_problems`). 모든 블록(목록 안 블록, REPL·노트북 블록, 파싱되지 않는 블록 포함)의 정의를 앞에서부터 쌓고, 독자가 실행하는 사용·운영 절에서만 파싱되지 않는 블록, 어디에도 정의되지 않은 이름, 글이 앞에서 정의한 함수나 `__init__`이 있는 클래스를 그 정의에 맞지 않게 부르는 호출(빠진 필수 인자, 없는 키워드, 넘치는 위치 인자, `domain/program.py::_signature_findings`)을 글 전체 검토의 수정 항목으로 넘깁니다. `import *` 뒤에는 정의되지 않은 이름을 판단하지 않습니다. 수정 뒤 다시 검사해 남은 문제는 PR 체크리스트에 올립니다. 사실 확인이나 검토 호출이 대체 모델로도 답하지 못하면 그 절 초안을 그대로 두고 어떤 검사가 실행되지 않았는지 실행 메모에 남깁니다.

**삭제가 남긴 고아.** 좁히기 뒤에도 근거 없는 문장은 코드가 지우는데(`domain/evidence_draft.py::drop_sentences`), 앞뒤 문장은 지운 문장과 함께 쓰였으므로 그 문장에 기대던 부분이 남을 수 있습니다. 공개 가이드 세 편(블로그 PR #160·#161·#162)에서 이런 부분이 확인되었습니다. 예제의 전제를 지운 뒤 남은 결론("100과 33.3의 평균"), 풀이를 지운 예시 도입, 본문의 해당 문장이 지워진 소절 제목입니다. 기존 장치는 이런 부분을 잡지 못했습니다. 좁히기 요청의 "삭제 주변을 이어 붙이라"는 지시는 작성자가 직접 지울 때만 적용되고, 마지막 코드 삭제 뒤에는 근거 판정만 다시 받습니다(`rejudged_units`). 얇아진 소절 병합(`merge_thin_subsections`)과 빈 제목 제거(`drop_empty_headings`)는 문장이 하나 이하로 남거나 아무것도 남지 않은 경우만 다룹니다. 그래서 삭제할 때마다 삭제 전 초안과 지운 문장을 비교해, 문구 목록 없이 구조로 고아를 찾습니다(`domain/orphans.py::deletion_orphans`). 근거를 인용하는 문장은 그 근거로 서고, 인용이 없는 문장(도입, 접속, `[[EX]]` 예시)은 이웃에 기대므로 이 문장들을 봅니다. 지운 문장 바로 뒤 같은 문단의 근거 없는 문장(`continues`), 문단 뒷부분이 모두 지워진 `[[EX]]` 예시(`setup`), 다음 블록이 통째로 지워진 예고 줄(끝이 `:`·"다음과 같습니다"·"아래와 같습니다", `lead_in`), 단어 줄기 둘 이상이 그 소절의 지운 문장에만 있던 `###` 이하 제목(`heading`, 한글 단어는 앞 두 음절, 라틴 단어는 앞 여섯 글자)이 대상입니다. 찾은 부분은 편집 트랜잭션 하나로 고치게 합니다(`application/evidence_writer.py::_mend`, 절의 검증기 묶음을 그대로 돌림). 수정이 바꾼 문장은 사실 확인을 다시 받고, 여전히 근거 없으면 다시 고치지 않고 지웁니다. 수정이 받아들여지지 않으면 해당 부분을 PR 체크리스트에 올립니다. 작성자가 다른 편집은 하면서 그대로 둔 부분은 문제없다는 판단으로 봅니다. 절 단계와 글 전체 수정의 정착(`_settle`) 모두 같은 경로를 탑니다. 로컬 가이드 checkpoint의 절 11개에서 근거 인용 문장을 하나씩 지워 본 245회 중 `continues` 72회(표본 19개 중 약 14개가 실제 의존), `setup` 2회, `heading` 4회(약 2개가 실제)가 나왔습니다. 마커가 없는 게시본(가이드 3편, 로컬 가이드 53편)에서 문장을 하나씩 지우면 `heading`은 1,591회 중 29회, 31,301회 중 394회 나왔고, 표본 24개 중 약 18개가 실제로 지운 문장의 내용을 이름으로 갖는 제목이었습니다. 이 수정 요청은 프롬프트에 새 문제 문구를 넣는 것이므로, 고친 결과의 품질은 유료 평가로 확인해야 합니다.

**글을 인용하는 PR 메모의 정리.** 중간 단계의 메모가 나중 수정으로 이미 해결되었는데도 체크리스트에 남는 경우가 있었습니다(LangGraph 가이드는 주장 항목 22개 중 3개). 그래서 코드가 다시 확인하는 항목을 담은 메모는 항목마다 짚은 구절을 함께 가집니다(`domain/quoted_notes.py::QuotedNote`). 대상은 절의 검증기가 아직 찾는 문제("still has", 각 문제의 `Problem.where`, `domain/verifiers.py::message_items`. 전체 글 수정마다 다시 기록됨)와 확인할 근거 없는 문장·지우지 못한 문장(주장 검사가 다시 판정)입니다. 어떤 수정도 다루지 않은 검토 문제와 고치지 못한 고아는 다시 확인하는 코드가 없으므로 정리하지 않고 늘 남깁니다. 나중 수정이 문장을 바꿔 써도 문제가 남을 수 있기 때문입니다(공개 가이드 세 편에서 문장이 바뀐 검토 항목 4개가 문제를 그대로 가짐). 엔진의 최종 메모(`EvidenceWriter.final_notes`, 가이드·서베이의 `assemble`)는 최종 본문이 짚은 구절을 더는 갖지 않는 항목을 빼고, 항목이 하나도 남지 않은 메모를 지웁니다. 비교할 때는 근거 표시·인용 키·생략 부호·공백을 무시합니다. 메모를 만들 때 초안에 없던 구절(검토 모델이 바꿔 쓴 인용)이나 구절이 없는 항목은 정리 대상에서 빠지고 늘 남습니다. 지운 문장을 알리는 메모는 지웠다는 사실 자체를 알리므로 그대로 둡니다. 한 절의 "still has" 메모는 그 절의 검증기 묶음이 마지막으로 돈 결과 하나만 남깁니다. 글 전체 수정마다 다시 기록되므로 예전에는 회차마다 같은 메모가 쌓였고(SGLang 가이드), 마지막 검사가 아무것도 찾지 못하면 구절이 없어 정리되지 않던 앞 메모도 지웁니다(`EvidenceWriter.final_notes`, 절 키는 제목과 검사 맥락의 지문, 기록은 `WriterState.leftovers`). 항목은 알린 문제의 (종류, 항목)도 가지므로(`QuotedItem.problems`, `domain/verifiers.py::message_reports`), 글 전체에 다시 돌리는 검사는 남은 메모가 이미 알린 문제를 빼고 알립니다(`EvidenceWriter.final_reports`). 가이드의 식별자 검사는 (종류, 항목)으로, 발행기의 작성 규칙 검사(`domain/markdown/lint.py::writing_notes`)는 (규칙과 걸린 글자, 구절)로 비교합니다. 구절은 근거 표시를 지운 절 본문과 게시 본문에서 잘린 폭이 달라, 걸린 글자 양옆이 서로의 앞뒤로 이어지는지로 같은 자리인지 봅니다(`same_passage`). 비슷한 문장인지는 보지 않습니다. 서베이는 게시 본문에서 근거 표시가 인용 링크로 바뀌므로, 링크가 구절 안에 들어오면 같은 자리로 보지 못해 두 번 남을 수 있습니다. 메모 문자열을 나중에 정규식으로 해석하지 않고, 단계 checkpoint에 항목 구조를 함께 저장합니다(`WriterState.quoted`, 발행 요청은 `PublishRequest.noted_rules`).

**파싱되지 않는 Python 블록.** 가이드 절의 검증기 묶음은 모든 절의 Python 블록을 `ast.parse`로 확인합니다(`domain/program.py::syntax_problems`, `domain/guide/evidence_guide.py::guide_draft_problems`). 위의 프로그램 검사는 사용·운영 절만 보므로 내부 구조 절의 깨진 블록은 지금까지 잡히지 않았습니다. REPL·노트북 블록과 첫 줄이 `# excerpt`인 발췌는 제외하고, `...` 자리표시는 파싱되므로 문제로 보지 않습니다. 문제는 블록의 첫 줄을 구절로 갖고 파서가 밝힌 원인은 넣지 않아, 결함을 남긴 채 고쳐 쓰거나 일부만 고친 블록은 새 문제로 세지 않습니다. 로컬 가이드 53편의 블록 896개 중 9개가 걸렸고(본문이 없는 시그니처, 메서드 조각, 닫히지 않은 펜스, 괄호가 남은 호출), 모두 독자가 그대로 붙여 넣을 수 없는 블록이었습니다. 공개 가이드 세 편의 블록 32개는 모두 파싱됩니다.

**실행 전 확인.** 모델을 부르기 전에 확인하고 실패합니다. 블로그 규칙에 없는 카테고리 유형이나 글 종류에 맞지 않는 유형(`application/run.py::check_post_type`), PR을 열 실행인데 `GITHUB_TOKEN`이 없는 경우(`check_pr_ready`), 검색 제공자 없이 `--search-query`를 준 가이드가 대상입니다. 서베이에서 근거를 하나도 남기지 못한 경우나 핵심 논문이 모두 근거를 남기지 못한 경우는 계획 거부가 아니라 실패(`EvidenceUnavailable`)로 보고합니다.

**비용 상한.** 근거 장부 엔진은 토큰 예산 대신 실행의 누적 추정 비용(목록가)을 호출마다 확인해, 상한을 넘으면 `TokenBudgetExceeded`로 중단합니다(`adapters/bedrock/usage.py::TokenUsageTracker._count`. 근거 장부 실행에서는 엔진 밖의 LangChain 호출도 포함). `sections` 엔진의 리뷰·요약도 같은 상한을 단계마다 확인합니다(`adapters/bedrock/usage.py::TokenBudgetGuard`). 상한은 `tech_guide.max_cost_usd`(기본 $60), `survey.write_max_cost_usd`(기본 $60), `explanation.max_cost_usd`(기본 $40), `summary.max_cost_usd`(기본 $12)이고, `null`이면 상한이 없습니다(`configs/config.py`).

## 5. 데이터 수집과 파싱

### 5.1 논문 소스

`adapters/scholarly/paper_source.py::resolve_paper_source`가 입력을 판별합니다.

- arXiv ID(신규형, `hep-th/9901001` 같은 구형, `arXiv:` 접두어, 버전 포함)와 arXiv URL은 `ArxivSource`가 됩니다. 메타데이터는 arXiv API에서 받고, PDF 내려받기는 그 메타데이터의 PDF 링크를 써서 다시 조회하지 않습니다. arXiv API가 ID 조회에 항목 없이 답하면(부하가 걸린 arXiv의 응답) 429·5xx처럼 다시 시도하고, 끝까지 비면 단건 조회는 `ArxivNotFoundError`, 일괄 조회(`fetch_metadata_batch`)는 `ArxivPaperError`입니다.
- 그 밖의 URL은 `PdfUrlSource`입니다. SSRF 검사 후 content-type과 `%PDF-` 매직 바이트로 실제 PDF인지 확인하며, 아니면 `NotAPdfError`입니다. 리디렉션은 직접 따라가며 hop마다 SSRF 검사를 다시 하고(최대 5회), 따라갈 대상이 없는 3xx(`Location`이 없거나 비었거나 읽을 수 없음)와 2xx가 아닌 응답은 저장하지 않고 `PaperSourceError`입니다. 제목은 본문에서 추출한 제목으로 대체합니다(`title_is_fallback`).

### 5.2 파싱

- arXiv 소스는 arXiv HTML(`arxiv.org/html`)을 먼저 씁니다(`adapters/documents/parser.py::HTMLRichParser`). HTML 페이지와 PDF 내려받기(`ArxivHandler._download`)도 arXiv API와 같은 프로세스 전역 제한기(3초에 1회)를 거치고, 오류 응답의 `Retry-After`(최대 60초)만큼 이후 arXiv 요청을 미룹니다. PDF 내려받기는 429·5xx면 제한기를 거쳐 두 번 더 시도합니다. 실패하거나 내용이 비면 PDF로 넘어가고, 그림은 PDF에서 잘라 로컬 파일로 씁니다. ar5iv는 쓰지 않습니다. 잃어버린 그림을 HTTP 200의 "NO IMAGE AVAILABLE" PNG로 돌려주기 때문입니다. 이렇게 얻은 논문 그림(arXiv HTML 그림, arXiv 원본에서 되살린 그림, PDF에서 잘라낸 그림)만 게시 단계에서 블로그로 복사합니다(7장).
- PDF는 Upstage Document Parse(`adapters/documents/parser.py::PDFParser`)로 파싱하고, 실패하면 PyMuPDF로 텍스트만 추출하고(`Content.text_only`), 그림과 표가 없다는 메모를 PR 체크리스트에 올립니다. Upstage 호출은 429·5xx·끊긴 연결만 두 번 더 시도하고(Retry-After가 있으면 최대 60초까지 따름), 읽기 시간 초과는 다시 과금되므로 재시도하지 않습니다. 키를 거부하면(401·403) 텍스트만 추출하지 않고 실행을 멈춥니다(`DocumentParseAuthError`). 빈 응답은 캐시하지 않습니다.
- 그림은 비전 모델(`figure_analysis_model_id`)로 분석하고, `adapters/documents/parser.py::attach_figure_context`가 본문의 이미지 마커에 경로와 분석을 붙입니다. 짝짓기는 순서가 아니라 요소 ID와 파일명으로 합니다.

### 5.3 HTML을 텍스트로

`adapters/documents/html.py::extract_text_from_html`이 HTML 구조를 유지한 텍스트를 만듭니다.

- 헤딩은 Markdown 헤딩, `<pre>`는 펜스 코드, 블록 요소 사이는 빈 줄입니다. nav, header, footer, aside는 버립니다.
- 수식은 MathML `alttext`(또는 TeX 주석)를 `$$…$$`로 옮기고, 디스플레이 수식은 앞뒤 빈 줄을 둔 별도 줄로 둡니다.
- 표는 `adapters/documents/html.py::table_to_markdown`이 완성된 GFM 표로 만듭니다. colspan·rowspan을 펼쳐 격자를 만들고, 여러 줄 헤더(thead 또는 숫자 없는 앞쪽 행, 최대 3행)는 열마다 공백으로 합쳐 한 행으로 만들며, 빈 칸은 `-`, 셀 안의 `|`는 `\|`로 씁니다. 캡션은 표 위에 둡니다.

### 5.4 속성과 인용

`adapters/documents/content_extractor.py::ContentExtractor`가 두 가지를 추출합니다.

- 속성(`extract_attributes`): 제목, 저자, 발행 조직(`affiliation`. 논문이 이메일만 적어 모델이 읽지 못하면 OpenAlex에서 저자 소속이 가장 많은 기관을 씁니다. 제목이 같은 레코드일 때만 쓰고 나라 표기는 떼며, PR 메모에 남깁니다. `adapters/documents/paper_reader.py::with_affiliation`), 규칙 파일의 주제 중 하나(`category`), 통제 태그(기본 하나로 논문 자신의 주제, 맞는 것이 없으면 없음, 방법이나 실험이 다루는 주제일 때만 둘째), 세부 키워드, `seo_title`. 키워드 재사용 후보로 블로그 글에 이미 쓰인 태그를 넘기되, 기존 표기는 그 태그가 이 논문 자신의 기여를 가리킬 때만 쓰고 아니면 논문의 용어를 씁니다(`application/run.py::RunContext.require_blog_tags`).
- 인용(`extract_citations`, 리뷰만): 참고문헌을 페이지 단위로 추출하며 최대 `MAX_CITATION_PAGES`(20)회입니다. 모델이 적은 arXiv ID는 중복 제거 전에 페이지마다 arXiv 메타데이터 한 번의 일괄 조회로 확인합니다(`adapters/documents/content_extractor.py::verify_arxiv_ids`). 제목이 일치하고(`titles_match`), 인용의 제1저자 이름이 레코드 저자에 있고, 인용 연도가 arXiv 첫 버전보다 1년 넘게 이르지 않을 때만 ID를 남깁니다. 다른 논문의 ID, arXiv에 없는 ID, 형식이 틀린 ID(`2024.01234`처럼 YYMM의 월이 없는 것)는 버리고 인용은 ID 없이 남으며, arXiv에 닿지 못하면 그 페이지의 ID를 모두 버립니다. 이런 인용은 요약 단계가 제목으로 찾습니다. 레거시 리뷰는 인용 요약에 실린 링크(제목으로 찾은 논문)를 `ReviewText.link_sources`로 넘기고, 발행 단계가 논문의 출처와 함께 링크를 확인합니다(7장).

인용 요약(`sections_engine/citation_summarizer.py::CitationSummarizer`)은 초록을 우선합니다. Crossref, OpenAlex(선택 API 키 `OPENALEX_API_KEY`를 `Authorization: Bearer`로 보냄. 키가 없으면 IP당 하루 약 100회 검색), Semantic Scholar(API 키가 있을 때만), arXiv 순서로 메타데이터를 찾고(`adapters/scholarly/metadata.py`, 속도 제한 포함, `Retry-After`가 60초를 넘으면 그 실행 동안 해당 제공자를 건너뜀), 제목 유사도 0.9 이상이고 버전 표기와 단어가 바뀌지 않은 경우(하이픈·영국식 철자 차이는 같은 단어)만 같은 논문으로 인정합니다(Crossref는 상위 5건 중 제목이 일치하는 레코드 가운데 제목 유사도가 가장 높은 것, OpenAlex는 상위 5건 중 첫 일치 결과). 제목의 내용어를 하나도 담지 않은 초록은 다른 논문의 것으로 보고 버리며, OpenAlex의 arXiv 레코드 초록은 믿지 않고 DOI의 arXiv ID로 arXiv에서 받습니다. 맞지 않는 초록은 요약하지 않으며, 초록도 본문도 찾지 못한 인용은 리뷰 노트(PR 체크리스트)에 올립니다. `prefer_full_text: true`면 arXiv 전문을 받습니다.

### 5.5 코드 저장소

`adapters/code/retriever.py::CodeRetriever`는 저장소를 얕게(depth 1, 단일 브랜치, 심볼릭 링크 제외) 시간 제한을 두고 clone합니다. 가상환경·벤더 디렉터리와 저장소 밖을 가리키는 파일은 건너뛰고, 코드베이스 요약을 만들고, 리뷰일 때만 Python 파일을 청크로 나눠(청크마다 분석 모델 호출 한 번) Titan 임베딩으로 `langchain_core`의 `InMemoryVectorStore` 색인(코사인 유사도)을 만듭니다(`bootstrap.py::PaperToolkit.inputs`). 요약은 코드베이스 요약만 씁니다. 색인은 실행마다 메모리에서만 만들고 저장하지 않습니다. 코드 분석 실패는 "코드 없음"으로, 색인 실패는 "코드 검색 없음"으로 처리하고 PR 노트에 남깁니다. 리뷰 절의 인용 요약이나 코드 검색이 실패해도 그 절은 그것 없이 쓰고 PR 노트에 남깁니다.

### 5.6 웹 조사

`adapters/web/research.py::WebResearcher`는 시드 경로 접두어(끝 `/` 포함) 안의 하위 페이지를 최대 8개 따라가며(확장자 없는 말단 페이지면 상위 디렉터리를 범위로 씀), 본문 영역의 링크를 우선합니다. 리디렉션 후 최종 URL 기준으로 링크를 해석하고, 5MB를 넘는 페이지는 건너뜁니다. 검색은 `tech_guide.web_search` 순서(기본 AgentCore Web Search → Tavily → Brave)로 하고, 앞 단계가 실패한 검색어만 다음 단계로 넘깁니다. 키가 없는 Tavily·Brave는 빠지고, 모두 없으면 검색을 생략합니다(`bootstrap.py::build_search_provider`). AgentCore Web Search는 서울 리전에 없어 `tech_guide.web_search_region`(기본 `ap-northeast-1`)으로 호출하며, 스택은 그 리전의 관리형 도구 `web-search.v1`에만 `InvokeWebSearch`를 허용합니다. 결과는 약 1천 자 발췌라 Brave처럼 페이지를 직접 가져옵니다. 한국어 검색어는 결과가 약하므로 검색어는 영어로 만듭니다. Tavily·Brave는 실패한 검색을 다시 시도하지 않고, AgentCore는 SDK 클라이언트가 한 번 더 묻습니다. 끝내 실패한 검색은 세어(`WebSearchProvider.failed_searches`) 실행 메모로 남깁니다. 권한 거부처럼 그 실행 내내 실패할 답을 받은 백엔드는 이후 건너뛰고, 실행 메모에 오류 코드를 남깁니다(`stopped_backends`). 페이지 본문·제목·URL의 프롬프트 경계 태그는 무력화합니다(`neutralize_prompt_tags`).

### 5.7 SSRF 방지

외부 URL은 `adapters/http/url_guard.py::assert_url_is_public`이 스킴과 해석된 IP를 검사하며, 전역 주소가 아닌 IP(사설, 루프백, 링크 로컬, CGNAT, 메타데이터 대역)는 모두 막습니다. `adapters/http/pinned_transport.py`는 검사한 IP에 연결을 고정해 DNS 재바인딩을 막고, 리디렉션마다 다시 검사합니다. 같은 전송 계층이 요청과 리디렉션마다 `http://`를 같은 호스트·경로의 `https://`로 바꿉니다(`adapters/http/url_guard.py::upgrade_to_https`, 명시한 `:80`은 뺌). Batch 보안 그룹은 443 아웃바운드만 열어 HTTP 요청은 제한 시간까지 멈춰 있게 되므로, 로컬과 Batch가 같게 동작하도록 HTTPS로만 가져옵니다. HTTPS를 지원하지 않는 사이트는 가져오기 실패가 됩니다.

## 6. 블로그 규칙과 검증

### 6.1 규칙 데이터

글을 정하는 파일은 각 블로그 저장소의 `_data/post_conventions.yml`입니다. `assets/post_conventions.yml`은 기준 명세로, 기준 블로그(bits-bytes-nn/bits-bytes-nn.github.io)의 파일이자 새 블로그가 복사해 고칠 예시입니다. `domain/conventions.py::PostConventions`가 읽는 항목은 다음과 같습니다.

| 키 | 의미 |
| --- | --- |
| `types` | `categories[0]` 값. `paper: true`인 유형은 논문 글(`paper_author` 필요), `cover`가 있으면 그 표지 |
| `topics` | `categories[1]` 값과 주제별 표지. 표지가 없으면 `/assets/images/default.jpg` |
| `forbidden_keys` | front matter 금지 키(`author`, 블로그 플러그인이 정하는 `last_modified_at`) |
| `tags.controlled` | 통제 태그 목록. 관련 글 연결의 기준. 맞는 태그가 없는 글은 붙이지 않습니다(관련 글 없음이 엉뚱한 관련 글보다 낫다는 블로그 `docs/writing.md` 규칙) |
| `tags.lowercase_words` | 태그 안에서 소문자로 쓰는 기능어 |
| `tags.aliases` | 퇴역 태그 → 대체 태그 |
| `math.defined_macros` | 블로그 `head.html`이 MathJax에 정의한 매크로. 이 목록의 매크로는 미정의 매크로 경고(`domain/markdown/lint.py::undefined_macros`)에서 빠짐 |
| `languages` | front matter `lang`에 쓸 수 있는 언어(필수, 하나 이상. 기준 명세는 `ko`, `en`). 첫 값이 사이트 언어로, `lang`이 없는 글은 이 언어입니다. 번역 글 파일은 `<id>-<lang>.md`(첫 값 밖의 언어)입니다 |

블로그 파일에 아직 없는 생성기 쪽 한도는 코드 기본값을 씁니다. 세부 태그 검증 상한은 10개(`TagSpec.max_specific`)이고 생성 목표는 5개(`GENERATED_SPECIFIC_TAGS`)입니다. 통제 태그는 생성 시 최대 3개(`max_controlled`)이며, `seo_title` 기준 길이(`seo_title_max_length`, 70자)는 페이지 `<title>`, 곧 제목에 종류별 `title_suffix`를 붙인 길이에 적용합니다(`PostConventions.page_title`, `title_room`). YAML 1.1 파서가 `on`을 불리언으로 읽는 문제는 `TagSpec._unbool`이 되돌립니다.

실행 중에는 GitHub 연동이 켜져 있으면 블로그 `base_branch`의 파일을 읽습니다(`adapters/github/conventions.py::load_conventions`). 블로그에 그 파일이 없으면(404) 기준 명세를 복사해 고치라는 `MissingBlogConventionsError`로 멈춥니다. 기준 명세는 다른 블로그의 규칙이기 때문입니다. 블로그에 닿지 못하면 일시적 오류(연결, 시간 초과, 429, 5xx)면 백오프를 두고 모두 세 번까지 시도하고(`adapters/retry.py::is_transient_error`), 그래도 실패하거나 401·403이면 기준 명세로 대체하지 않고 `BlogConventionsUnavailableError`로 멈춥니다(PR도 어차피 실패합니다. 401·403이면 토큰과 저장소를 확인하라고, 토큰이 없거나 API 사용 한도가 끝났으면(`X-RateLimit-Remaining: 0`) 그렇다고 알립니다). 기준 명세는 GitHub 연동이 꺼진 실행만 씁니다. 실행은 모델 호출 전에 `output_language`가 `languages`의 첫 값(사이트 언어)과 같은지도 확인합니다(`PostConventions.language_problem`, `application/run.py::check_post_type`). 다르면 검증이 모든 글을 사이트 언어로 판정하기 때문입니다. 언어는 주 하위 태그로 비교하므로(`primary_subtag`, `en-US`는 `en`) 지역 태그도 맞게 판정하고, 파일 이름의 번역 접미어와 `lang` 값은 spec에 적힌 그대로 씁니다. GitHub 연동이 꺼진 실행(기준 명세)에서는 경고만 하고 계속합니다. 발행 직전에 한 번 더 읽어 바뀌었으면 새 규칙을 따릅니다(7절). 기준 명세와 기준 블로그의 불일치 검사는 관리자용 선택 검사입니다(12절).

### 6.2 결정적 후처리

검증 전에 코드가 다음을 고칩니다.

- **front matter 조립**(`domain/post_format.py`): `author`는 쓰지 않습니다. 논문 글은 `paper_author`(발행 조직)와 `subtitle`(모델이 쓴 부제 → 본문 첫 H1 → TL;DR 첫 문장 순, 제목과 같으면 다음 후보)을 두고, 블로그가 인용 수를 조회하는 `paper_doi`를 둡니다(arXiv 논문은 arXiv DOI `10.48550/arXiv.<id>`, 그 밖에는 논문의 DOI가 있을 때만. `domain/ids.py::bare_doi`가 `doi.org` URL·`doi:` 접두를 떼고 arXiv DOI의 버전 `vN`을 지우며, 그래도 맨 DOI가 아니면 넣지 않음. arXiv가 아닌 DOI의 `/v1/` 같은 부분은 DOI 이름이므로 그대로 둠; 블로그는 Semantic Scholar에서 조회). `seo_title`은 페이지 `<title>`(제목에 spec의 종류별 `title_suffix`, 한국어 리뷰면 " 논문 리뷰"를 붙인 것)이 70자를 넘을 때만 넣고 접미사 자리를 남겨 줄이며, 모델 후보가 없거나 길거나 spec의 `seo_title_min_length`(12자)보다 짧으면(`PostConventions.seo_title_too_thin`, "GEPA"처럼 이름만 있는 경우. 게시 검사도 같은 기준으로 거부) 콜론 앞부분이 상한의 3분의 1 이상이고 상한 안이면 그것을, 아니면 제목을 단어 경계에서 잘라 씁니다(`shorten_title`). 자른 제목은 이름이 앞에 남고, 끝의 기능어(via, for, and, vs., & 등. 약어·표지 글자인 OR, A는 남김)와 구두점은 지우며, 한 단어가 상한보다 길면 상한에서 자릅니다(`cut_title`). 콜론은 `": "`만 부제 구분으로 봅니다(re:Invent 같은 단어 안의 콜론 제외). 카테고리 주제와 표지는 spec에서 정하고(`resolve_topic`, `PostConventions.cover_for`), `use_math`는 블로그 lint가 `$$`를 찾는 줄(블로그 lint의 펜스 밖, 코드 스팬 제외. 들여쓰기 코드 블록은 포함하고 인용문 안 펜스는 제외; `domain/markdown/math.py::has_math`)에 `$$`가 있을 때만 켭니다. `date`는 논문 발행일입니다. 이미 게시된 글을 바꾸는 글은 그날(UTC)을, 게시한 날 당일이 아니면 `modified`로 넣어, 블로그의 `<lastmod>`·`dateModified`·피드 `<updated>`가 바뀐 것을 알립니다. 논문 글의 `description`은 마무리 단계(요약은 요약 호출)가 쓴 검색 설명이며, 없으면 넣지 않고 블로그가 첫 문단에서 만듭니다. 글 끝의 참고 목록(논문 글의 `### References`, 가이드의 `### Sources`)은 `* [제목](URL)` 줄이며(`link_list`), 같은 URL(끝 `/` 무시)은 한 번만 넣고 제목이 없거나 자리표시자이거나 URL과 같으면 URL을 링크 글자로 씁니다. 제목은 외부 입력이라 HTML을 이스케이프하고 `[`, `]`, `|`(목록 항목이 표가 됨), `{`, `}`(Liquid)를 엔티티로 바꾸며(`md_link_text`), URL은 공백·괄호·`|` 같은 문자를 퍼센트 인코딩합니다(`md_link_url`, 이미 인코딩된 문자는 유지). 가이드 출처의 제목은 수집한 페이지의 제목입니다.
- **태그**(`domain/tags.py::normalize_tags`): 공백·`_`는 하이픈, `&`는 `and`, `/`와 따옴표는 삭제, 연속 하이픈 축약, 맨 앞 `.`·`+` 삭제, 첫 단어와 마지막 단어 사이의 기능어는 소문자로 바꿉니다(블로그 lint `script/lint-posts.rb`와 같이 끝의 `In`·`On`은 `Opt-In`처럼 그대로). 그다음 별칭을 대체 태그로 바꾸고, 대소문자를 무시해 중복을 없애며, 제목 전체·콜론 앞·콜론 뒤와 같은 태그를 지웁니다. 통제 태그는 닫힌 목록만 남기고, 세부 태그 중 통제 태그와 같은 것은 통제 쪽으로 옮깁니다. 발행 순서는 세부 태그 다음 통제 태그입니다.
- **수식**(`domain/markdown/math.py::normalize_math`): `\(…\)`·`\\(…\\)`는 `$$…$$`로, `\[…\]`는 앞뒤 빈 줄을 둔 디스플레이 `$$`로 바꿉니다. `$$` 안의 `\_`는 `\text{}`·`\texttt{}` 안을 빼고 `_`로 되돌리고, 한 줄 전체가 `$$`인 수식 앞뒤에 빈 줄을 넣습니다(표·목록 제외). 확률·정책 인자 안의 조건부 `\|`·`\Vert`는 `\mid`로, 합의 상한으로 쓰인 `\lVert x \rVert`(길이)는 `\lvert x \rvert`로 바꿉니다(노름과 KL 발산의 `\|`는 그대로). 블로그 lint가 수식으로 읽는 단일 `$…$`(가격이 아닌 것)와, 숫자로 시작하지만 TeX 명령·`^`·`_`가 든 단일 `$…$`(`$256 \times d$`, 가격에는 없음)는 `$$…$$`로 바꿉니다. 짝을 지은 뒤에도 TeX가 단일 `$`에 붙어 남는 줄은 손대지 않고 검증에 맡깁니다(`_double_single_dollars`). 코드는 건드리지 않습니다.
- **Markdown**(`domain/markdown/lint.py::lint_markdown`): 헤딩 앞 빈 줄, 생성용 envelope 태그 제거, H1을 H2로 올리고 한 단계 넘게 깊어진 헤딩을 앞 헤딩 바로 아래 단계로 올리기, 네 번째부터의 콜아웃(`> **라벨:** …`)을 일반 문단으로 풀기, 가짜 HTML 태그 이스케이프, 코드 밖 링크의 `http://`·`//` 대상을 `https://`로 바꾸기(`upgrade_http_links`. 블로그 CI의 htmlproofer가 `enforce_https` 기본값으로 `<a>`·`<link>` href와 `<img>` src·srcset의 http를 실패시키므로 인라인 링크·이미지, 참조 정의, 자동 링크, HTML 속성만 바꾸고 코드와 링크가 아닌 맨 URL은 그대로 둠)를 처리합니다. `drop_unknown_images`는 알려진 그림(논문 그림, 가이드에 제공한 이미지)이 아닌 이미지를 지우고, `fill_image_alts`는 빈 alt를 그림 캡션으로 채우며, 한국어 글의 영어 alt는 가장 가까운 헤딩으로 바꿉니다. 원 논문 번호 참조, 영어 어간에 붙인 하다·되다 활용형(`prefill합니다`, `prefill하면서`, `swap-in되어`. 대문자 약어(`SVD하면`)와 조사 `한테`는 제외. 3.1의 용어 규칙 중 마지막 규칙), 이중 피동(`되어진`, `보여지는`), 조사나 명사형이 붙은 닫힌 직역 패턴(`에 있어서는`·`에 있어서도`·`에 있어서의`, `학습함에 있어`. 맨 `에 있어서`는 LLM 검사에 맡김), 글쓴이 문장 끝에 붙은 콜론(`같습니다:`) 같은 규칙 위반(`writing_issues`)은 게시 직전 본문에서 다시 찾아 PR 체크리스트에 올립니다. 이중 피동·직역 패턴과 콜론 규칙은 블로그 lint(`script/lint-posts.rb`의 문체 규칙)와 같은 정규식과 같은 예외로 찾습니다(`style_hits`): 블로그 lint의 펜스 밖 산문 줄에서 헤딩, 인용 블록(`>`), 표 행(목록 아래 들여쓴 표 포함), 참고 문헌 목록(`References`·`참고 자료` 등 헤딩 아래)과 디스플레이 수식 줄을 빼고, 따옴표 안, 이미지 문법(alt), 코드 스팬, `$$` 안을 지운 글자를 봅니다. 들여쓰기 코드 블록은 블로그 lint처럼 산문으로 읽고, 인용문 안 펜스(`` > ``` ``)는 블로그 lint처럼 코드로 읽습니다.
- **실행되는 HTML 제거**(`domain/markdown/lint.py::escape_active_html`, `lint_markdown` 안): 누가 썼든 독자 브라우저에서 코드를 실행하거나 다른 문서를 불러오는 마크업은 글로 보이게 바꿉니다. 판정은 브라우저가 읽는 대로 합니다. `<`가 태그를 열 수 있는 위치마다 따로, HTML 토큰화 규칙(따옴표 안의 `>`)으로 끝을 찾은 태그를 `html.parser`로 읽어(이름 소문자, 엔티티 해석, `/`·줄바꿈 구분) 실행 요소(`script`·`style`·`object`·`embed`·`meta`·`form`·`base` 등), `on*`·`srcdoc`·`formaction` 속성, 안전하지 않은 URL 속성 값이 있으면 이스케이프합니다. 안전한 URL은 상대 경로, 앵커, `http(s)`, `mailto`, `tel`, 인라인 이미지(`data:image/`)이며 엔티티를 바뀌지 않을 때까지 풀고 공백·제어 문자를 지운 뒤 판단합니다(`safe_url`). 코드 밖의 모든 링크·이미지 대상(`](대상`)과 줄 처음의 링크 정의(인용문·목록 안 포함, 각주 제외, 제목 앞까지 전체)도 같은 기준으로 보고 안전하지 않으면 `#`로 바꾸며, 값을 넣는 kramdown 속성 목록(`{: onclick=…}`, 여러 줄 포함)은 글로 보이게 합니다(클래스·id 목록은 유지). 코드와 수식은 그대로 둡니다. 이 판정은 Markdown 원문에서 kramdown의 해석을 따라가므로 두 해석기가 어긋나는 지점이 남을 수 있습니다. 확실한 방어는 블로그 쪽의 렌더링된 HTML 허용 목록 정리나 CSP입니다.

### 6.3 검증 규칙

`domain/validation.py::validate_post(markdown, spec, kind, file_name=, site_posts=)`는 순수 함수이며 `Violation(level, rule, line, message)` 목록을 돌려줍니다. `site_posts`는 블로그 글의 front matter(`adapters/github/conventions.py::fetch_blog_posts`가 태그 후보와 함께 한 번 읽음, `RunContext.require_blog_posts`)이고, 이번 글이 대체하는 글(정규화한 슬러그가 같은 글)은 비교에서 뺍니다. 코드 블록 안은 검사하지 않습니다. 다만 블로그 lint를 옮긴 수식·문체 규칙은 블로그 lint가 읽는 줄을 그대로 읽어, 들여쓰기 코드 블록도 검사합니다(`domain/markdown/math.py::blog_line_roles`, 블로그 lint의 `fences`와 본문 루프). 블로그 lint처럼 인용문 안 펜스(`` > ``` ``)는 코드입니다. 맨 펜스는 맨 닫는 표시로만 닫히므로 맨 ```` ```markdown ```` 블록 안의 `` > ``` `` 줄은 예시의 일부이고, 인용문 안 펜스는 같은 인용문의 닫는 표시(`` > ``` ``)에서 닫히거나 인용문이 끝나는 빈 줄에서 닫히지 않은 펜스로 끝납니다. 이 줄에는 맨 `|`·`\[` 같은 이 저장소만의 수식 규칙을 적용하지 않습니다. 논문 글의 표 행 수치가 원문의 한 줄이나 한 표 안에 함께 나오지 않으면(`unsourced_table_numbers`) PR 체크리스트에 메모로 올립니다.

수치 대조(`unsourced_numbers`)는 숫자와 바로 뒤의 단위를 함께 읽습니다. 천 단위 쉼표, 끝자리 0, 부호, `%`는 무시하고, 단위는 닫힌 목록입니다(영문 `K`·`M`·`B`·`T`와 `thousand`·`million`·`billion`·`trillion`, 한국어 `천`·`만`·`백만`·`천만`·`억`·`조`). 단위가 붙은 수는 같은 양일 때만 맞으므로 `70억`은 원문의 `7B`와 맞고 `7억`은 맞지 않습니다. 단위 없는 수는 원문 어디든 같은 값이 있으면 맞습니다. 앞에 영문자가 붙은 수(`H800`, `Qwen3`)는 이름으로 봅니다. `12만 8천`·`1억 2000만` 같은 합성 수는 한 양으로 읽어 `128K`·`120M`과 맞습니다. 합성 수가 아닌 홀로 쓴 `N만`은 `만`이 조사 "~만"일 수도 있으므로, 원문에 N이나 N×10⁴ 중 하나가 있으면 맞는 것으로 봅니다(단어 목록으로 뜻을 추측하지 않음).

| 규칙 | 수준 | 조건 |
| --- | --- | --- |
| `front-matter` | error | front matter가 없거나 YAML이 아님 |
| `forbidden-key` | error | `forbidden_keys`의 키가 있음(`author`, 그리고 블로그가 파일명 날짜로 채우는 `last_modified_at`) |
| `date` | error | 파일명이 `YYYY-MM-DD-`로 시작하지 않거나 `date:`(시각 없는 날짜 포함)가 파일명 날짜보다 늦음(UTC). 블로그는 `future: true`로 빌드하므로 미래 날짜 자체는 규칙이 아님 |
| `title` | error | 제목이 비어 있음 |
| `categories` | error | `[<유형>, <주제>]`가 아님, 모르는 유형·주제, 산출물 종류와 유형의 `paper` 여부 불일치 |
| `cover` | error | `cover_for(유형, 주제)`와 다름 |
| `paper-author` | error | 논문 글에서 문자열 하나가 아니거나 비었거나 `et al`이 있음(블로그 lint처럼 대소문자 무시, 위치 무관), 가이드·서베이에 있음 |
| `paper-doi` | error | 논문 글의 `paper_doi`가 있는데(빈 값 포함) 맨 DOI(`10.<등록자>/<접미사>`, 공백·`?`·`#` 없음)가 아님, arXiv DOI(`10.48550/…`)가 버전 `vN`으로 끝남, 가이드·서베이에 있음(블로그 lint와 같은 규칙) |
| `subtitle` | error | 논문 글에서 비었거나 제목과 같음 |
| `seo-title` | error | 제목에 `title_suffix`를 붙인 `<title>`이 70자 초과인데 `seo_title`이 없음, 또는 `seo_title`에 붙인 것이 70자 초과, 또는 `seo_title`이 `seo_title_min_length`(12자) 미만 |
| `translation` | error | `lang`이 spec의 `languages`(`ko`/`en`)가 아님, 번역본에 `translation_id`가 없음, `translation_id`가 있는데 `lang`이 없음, 파일명(날짜 뒤)이 `<translation_id>`(사이트 언어, `languages`의 첫 값)·`<translation_id>-<lang>`(그 밖의 언어, 기준 명세에서는 `-en`)이 아님, `-<lang>` 글에 `translation_id`가 없음, 블로그의 다른 글이 이 글을 `translation_id`로 가리키는데 이 글에 `translation_id`가 없음, 같은 `translation_id`의 같은 `lang` 글이 이미 있음 |
| `tags` | error | 비어 있음, 퇴역 태그(대소문자 그대로 비교), 형식 위반(`[A-Za-z0-9][A-Za-z0-9.+-]*`가 아님, 첫 단어와 마지막 단어 사이의 기능어가 소문자가 아님; 블로그 lint와 같은 규칙), 세부 태그 상한 초과 |
| `tags` | warning | 통제 태그 3개 초과(논문에 없는 세부 태그 구절은 `application/use_cases/paper.py::_tag_notes`가 PR 메모로 남김. 블로그의 주제 영역을 가리키는 통제 태그는 논문에 없어도 되므로 제외) |
| `headings` | error | 본문 H1, 헤딩 레벨 건너뜀, 논문 글이 `## TL;DR`로 시작하지 않음, TL;DR이 비어 있음, 리뷰 TL;DR에 `###` 질문이 없음 |
| `use-math` | error | `use_math`와 `$$` 존재 여부(`has_math`, 블로그 lint와 같은 판단)가 다름 |
| `math` | error | 블로그 lint가 읽는 줄(인용문 안과 들여쓰기 코드 블록 포함, 인용문 안 펜스 제외)에 블로그 `script/lint-posts.rb`와 같은 규칙: `\(…\)`·`\\[…\\]` 잔존, 단일 `$` 옆의 TeX(`}$`, `$\명령`), 단일 `$` 사이의 수식, 문단 안에서 짝 없는 `$$`, 닫히지 않은 여러 줄 `$$` 블록, 디스플레이 `$$` 앞뒤 빈 줄 없음, `$$` 안 `\_`(`\text` 밖), 인라인 수식 안 한글, kramdown이 글로 보여 주는 줄에서만 인라인 수식이 여럿인 줄이나 표 행의 수식 안 맨 `|`와 한 백슬래시 `\[…\]` |
| `table` | error | 표는 블로그 lint처럼 헤더 다음 줄이 구분선(칸마다 `-` 하나 이상)일 때 시작, 구분선 셀 수가 헤더와 다름, 데이터 행 셀이 헤더보다 많음(적으면 kramdown이 채우는 그룹 라벨 행), 빈 헤더 셀(첫 셀 포함. 첫 셀은 행의 종류 `구분`·`모델`을 씀; `\|`만 든 셀은 빈 셀이 아님), 첫 데이터 행이 하위 헤더(첫 셀이 비고 블로그 lint의 수 셀 `[-+]?[\d.,]+%?`이 없음), 바로 위 행과 같은 행, 표 행의 `$$` 안 막대 기호(게시 단계가 `\vert`·`\Vert`로 바꿈) |
| `table` | warning | 같은 헤더 라벨이 바로 옆에 반복 |
| `image` | error | arXiv(`arxiv.org`와 하위 도메인) 원격 이미지 잔존, `data:` 이미지, `/assets/images/<파일>`이 아닌 로컬 경로 |
| `image` | warning | 그 밖의 원격 이미지(`remote image not localized`: 문서 사이트·블로그 등 남의 이미지는 저작권 때문에 복사하지 않고 원본 링크로 두므로, 링크가 살아 있는지와 출처 표기를 사람이 확인) |
| `image-repeat` | warning | 같은 이미지(`src`)를 본문에 두 번 이상 보여 줌(그림을 잘못 고른 경우가 많음) |
| `seo-title` | warning | `seo_title`이 제목의 앞부분을 부제(`: `) 앞이 아닌 곳에서 자른 것(구절 중간에서 끊겼을 수 있음) |
| `link` | error | 코드 밖의 ar5iv 링크·이미지(`ar5iv.`; 블로그 lint와 같은 규칙), 게시 단계의 `https://` 변환 뒤에도 남은 `http://`·`//` 링크·이미지 대상(htmlproofer가 실패시키는 `<a>`·`<link>` href, `<img>` src·srcset) |
| `style` | error | 이중 피동·직역 패턴(`되어진`, `보여지는`, `에 있어서는`, `학습함에 있어`)이나 `다:`로 끝나는 문장(블로그 lint와 같은 정규식과 예외. 정규식은 spec의 `prose`이며 기준 명세와 같은지 테스트가 확인, 6.2의 `style_hits`) |
| `lightbox` | error | `<a class="glightbox">`의 `href`가 안쪽 `<img>`의 `src`와 다름(페이지 URL은 빈 iframe으로 열림. 출처는 캡션에 씀; 블로그 lint와 같은 규칙) |
| `description` | error | front matter `description`에 `$$`·강조·백틱·링크·태그·`{{`, 페이지 `<title>`(`head.html`처럼 모든 글이 `seo_title`(없으면 제목)을 쓰고, 글 종류의 `title_suffix`가 그 언어에 있으면(한국어 리뷰·요약의 " 논문 리뷰"·" 논문 요약") 그것을 붙인 길이)보다 길지 않음, 블로그의 다른 글과 같음(공백 정규화) |
| `description` | warning | 논문 글에 `description`이 없음(블로그가 첫 문단에서 만듦), 길이가 120–160자 밖(블로그 메타 설명은 160자), `description`이 없는데 첫 문단에 수식 |
| `envelope` | error | 생성용 태그(`</explanation>` 등) 누출 |
| `citations` | error | 서베이 본문에 렌더링되지 않은 인용 키(`[@…]`), 본문이 링크한 논문이 `### References`에 없음. 링크는 발행 단계와 같은 파서(`domain/markdown/links.py::markdown_links`: 인라인, 제목 붙은 링크, 중첩 괄호, 자동 링크, 참조 정의)로 읽고 `link_key`로 비교하므로, arXiv의 초록·PDF·`www.`·버전·arXiv DOI 링크와 `doi.org`·`dx.doi.org` 링크가 각각 같은 논문입니다. 계획에 없는 논문(다른 호스트 포함)의 링크는 발행 단계가 링크 글자만 남깁니다(7장) |
| `references` | error | 서베이에 `### References`가 없음, 목록의 참고 문헌이 본문 산문에서 한 번도 인용되지 않음(코드가 붙인 연표는 모든 논문을 링크하므로 표 줄의 링크는 세지 않음). 목록은 다음 헤딩에서 끝나므로 그 뒤의 `### 참고 자료`/`### Further reading`(사용자 참고 자료 글)은 인용을 요구하지 않습니다 |
| `image-alt` | warning | 한국어 글의 이미지 alt에 한글이 없음 |
| `list` | warning | 디스플레이 수식 뒤에서 번호 목록이 2 이상으로 다시 시작함(목록이 끊김) |
| `liquid` | error | `{% raw %}` 밖의 `{{ }}`·`{% %}`(코드 블록 포함; 게시 단계가 자동으로 감쌈) |
| `html` | error | 브라우저가 지우는 태그(`<think>`, `<s>`, `<input>`, 속성 없는 `<img>`; 게시 단계가 자동 이스케이프) |
| `code` | error | 닫히지 않은 코드 펜스(인용문 안 펜스는 인용문이 끝나는 빈 줄까지 닫는 `` > ``` ``가 없으면 그 자리에서), 코드 블록 언어 표시에 공백(인용문 안 펜스 포함; 게시 단계가 첫 단어만 남김) |

`Publisher._validate`가 이 함수를 호출합니다. error가 하나라도 있으면 저장·업로드·PR을 모두 하지 않고, 글과 위반 목록을 작업 폴더의 `<slug>.rejected.md`에 남기며 S3 버킷이 있으면 `<prefix>/rejected/<slug>.rejected.md`에도 올린 뒤 `PostValidationError`를 던집니다. warning은 `PublishRequest.validation_warnings`에 담겨 PR 본문의 `- [ ]` 체크리스트가 됩니다.

## 7. 발행

발행 직전 `application/run.py::publish_artifact`는 먼저 본문의 링크를 글의 출처와 맞춥니다(`domain/publishing.py::verify_post_links`). 글 종류마다 생성 단계가 `PublishRequest.link_sources`(`domain/markdown/links.py::LinkSources`)를 채웁니다. 논문 글은 논문의 arXiv ID·DOI·PDF, 확인된 인용 ID, 저장소, 논문 본문과 코드 요약에 적힌 URL(`Paper.link_sources`), 가이드는 수집한 페이지의 요청 URL과 리디렉션 후 URL(`TechGuide.link_urls`), 서베이는 계획의 논문과 참고 자료 글(`domain/survey/post.py::plan_link_sources`)입니다. 코드와 수식 밖에서 사이트 밖으로 나가는 링크(인라인, 자동 링크, 참조 정의)의 대상이 이 출처에 없으면 링크 글자만 남기고(`verify_links`), 지운 대상을 실행 노트 한 줄로 올립니다. 링크는 `link_key`로 비교합니다. 논문은 arXiv·DOI의 모든 표기가 같은 키이고, 그 밖의 URL은 수집 단계의 페이지 키(`domain/urls.py::normalize_url`)에서 scheme과 `www.`를 뺀 키라 scheme, `www.`, 끝 `/`, fragment, 쿼리 매개변수 순서, 추적 매개변수(`utm_*` 등)와 언어·탭 매개변수를 무시합니다. arXiv 링크는 ID로만 인정하고, 그 밖의 URL은 출처 본문에 적혀 있어도 인정합니다. 앵커(`#…`)와 사이트 경로, 이미지(그림 검사의 대상)는 확인하지 않습니다. 다시 발행하는 저장된 글(`scholar-lens publish`)은 처음 쓸 때 확인했으므로 `link_sources`가 없습니다.

이어서 블로그 규칙을 시작 때와 같은 로더(`load_run_conventions`)로 한 번 다시 읽습니다(`refresh_conventions`). 긴 실행 중에 블로그가 규칙을 바꿀 수 있기 때문입니다. 시작 때 읽은 규칙과 다르면 새 규칙으로 검증하고, 모델 호출 없이 다시 계산할 수 있는 `cover`를 front matter의 `categories`(유형, 주제)에서 새 규칙으로 다시 정하며(`domain/post_format.py::with_spec_cover`), PR 체크리스트에 "Blog conventions changed during the run" 메모를 올립니다. 유형 이름은 설정에서 오므로 다시 정할 것이 없고, 모델이 고른 주제·태그·`description`은 그대로 두어 새 규칙의 검증에 맡깁니다. 다시 읽지 못하면(네트워크 오류 등) 기준 명세로 대체하지 않고 시작 때 규칙으로 검증합니다(`refresh_conventions`가 `BlogConventionsUnavailableError`를 잡음).

`adapters/github/publisher.py::Publisher.publish` 순서입니다.

1. 모델이 입력에서 그대로 옮긴 방어용 태그 표식(`domain/prompt_safety.py::strip_defanging`)을 front matter와 본문 모두에서 지우고, 본문에 `domain/markdown/lint.py::publish_body`를 적용합니다. 닫히지 않은 코드 블록 닫기, 들여 쓴 코드 블록을 펜스로 바꾸기(블로그 lint는 들여 쓴 코드를 산문으로 읽음), 콜아웃 3개 제한, `normalize_math`, `lint_markdown` 순서이며, 절 루프의 게시 차단 검사도 같은 함수를 씁니다.
2. `ImageLocalizer`가 논문 자신의 그림만 블로그 규칙에 맞게 옮깁니다. 대상은 arXiv(`arxiv.org`와 하위 도메인) 이미지와 PDF에서 잘라낸 로컬 그림이며, 판정은 `adapters/github/publisher.py::_is_paper_figure` 한 곳에서 합니다. arXiv 링크는 버전이 바뀌면 깨지고 블로그가 크기를 넣지 못하므로 복사합니다. 그 밖의 원격 이미지(문서 사이트, 블로그, 참고 자료)는 저작권이 원작자에게 있으므로 내려받지 않고 원래 URL 그대로 두며, 검증의 `image` warning으로 PR 체크리스트에 올라갑니다(6.3). arXiv 이미지는 URL 검사와 IP 고정 전송을 거쳐 HTTPS로 내려받습니다(`http://`는 `https://`로 바꿈: Batch는 443 포트만 나갑니다. 읽기 30초, 전체 60초, 리디렉션 5회, 20MB 상한, 도구를 밝히는 `User-Agent`). 내려받거나 읽은 그림이 ar5iv의 "NO IMAGE AVAILABLE" PNG(MD5 `ded85833…`, 325×400)이면 arXiv HTML 그림 URL(`arxiv.org/html/<id>v<N>/<경로>`)의 논문 원본(`arxiv.org/e-print/<id>v<N>`, arXiv 속도 제한기 경유, 100MB·180초 상한)에서 같은 경로의 그림 파일을, 없으면 파일 이름(확장자 제외)이 같은 유일한 파일을 찾아 씁니다(`adapters/documents/images.py::source_figure`: PNG·JPEG는 그대로, PDF는 PyMuPDF로 렌더링, EPS는 렌더러가 없어 실패). PNG·JPEG·GIF(애니메이션 유지)는 매직 바이트로 확인해 그대로 저장하고, SVG는 PNG로 래스터화합니다(`adapters/documents/images.py::svg_to_png`). SVG는 그림을 만든 쪽이 정하는 외부 입력이라, 외부 참조를 지우고 캔버스 크기를 4096px 안으로 고정한 뒤 시간·메모리를 제한한 자식 프로세스에서 렌더링합니다(동시 2개). 세부 규칙은 `adapters/documents/images.py`의 함수 docstring과 상수 주석에 있습니다. WebP, AVIF(Pillow에 플러그인이 있을 때), BMP, TIFF는 PNG로 바꾸고(`adapters/documents/images.py::raster_to_png`: 5천만 픽셀 초과는 거부, 긴 변 4096px), 그 밖의 형식과 읽을 수 없는 데이터는 실패로 봅니다. 저장할 파일이 5MB를 넘으면 PNG·JPEG는 긴 변 2048px PNG로 줄이고, GIF(줄이면 애니메이션이 사라짐)나 줄여도 넘는 파일은 실패로 봅니다. 저장 이름은 첫 등장 순서대로 `<slug>-<n>.<ext>`이고, 본문 경로는 `/assets/images/<slug>-<n>.<ext>`로 바꿉니다. HTML로 쓴 그림(`<img src>`, 손으로 쓴 그림이나 lightbox)도 논문 그림이면 Markdown 이미지와 같은 방식으로 저장하고, 저장한 이미지를 가리키는 `<a href>`(lightbox 링크)도 같은 경로로 바꿔 `href`와 `src`가 같게 둡니다. 코드 안의 예시는 바꾸지 않습니다. 파일은 `<work_dir>/blog-images/<slug>/`에 모읍니다. 같은 논문의 요약과 리뷰가 작업 폴더를 같이 쓰므로, 재실행은 자기 슬러그 폴더만 비우고 S3 업로드와 PR에도 자기 이미지만 넣습니다. 그림 하나라도 저장하지 못하면 `PostAssetError`이고, 이 오류도 검증 실패처럼 글을 `<slug>.rejected.md`(S3 버킷이 있으면 `<prefix>/rejected/`에도)로 남긴 뒤 던집니다. `/assets/` 경로와 `data:` URL은 그대로 두며, `data:` 이미지는 검증에서 error입니다.
3. 검증합니다(6.3). 파일 이름 규칙(날짜, 번역 이름)은 4의 최종 파일 이름으로 검사합니다.
4. `<work_dir>/<YYYY-MM-DD>-<slug>.md`로 저장합니다. 파일명 날짜는 게시일(UTC)이고, front matter `date`는 논문 발행 시각입니다(가이드는 생성 시각, 서베이는 계획의 `created_at`). 블로그에 이미 있는 글을 바꾸는 실행(`PublishRequest.published_path`, 아래)은 그 글의 파일 이름을 그대로 쓰고, 슬러그(이미지 이름과 `blog-images/<slug>/`)도 그 글의 것입니다. 블로그가 UTC로 빌드하므로 두 날짜 모두 UTC로 씁니다. `slugify`는 ASCII 슬러그를 만들고(80자 안에서 단어 경계로 자름), ASCII 글자가 없는 제목은 `untitled-<8자리 해시>`로, 글자·숫자가 하나도 없는 제목은 `untitled`로 바꿉니다.
5. S3 버킷이 있으면 글은 `<prefix>/posts/`, 이미지는 `<prefix>/assets/images/`에 올립니다. PR을 열지 않는 실행(`--no-pr`, `publish_artifact`가 `PublishRequest.draft_id`를 `<UTC 시각>-<난수 8자>`로 정함)은 글·요청·이미지를 모두 그 실행의 `<prefix>/posts/drafts/<draft_id>/`(이미지는 그 안의 `blog-images/<slug>/`)에 올립니다. 평가용 재실행이 병합된 글과 같은 키에 써서 나중의 `publish s3://…`가 평가 글을 다시 올리는 일을 막기 위해서입니다. 경로 규칙은 `domain/publishing.py::s3_post_folder`·`s3_images_folder`·`s3_rejected_folder` 한 곳에 있고, `publish s3://`의 이미지 읽기도 같은 함수를 씁니다. 이미지 하나라도 실패하면 오류입니다. 업로드는 항상 비공개 객체이며(ACL 없음), 글은 이미지를 블로그 저장소에서 읽습니다.

`application/run.py::publish_artifact`는 `create_pr`이고 GitHub 연동이 켜져 있으면 `create_pull_request`를 호출합니다. PR 실패(`PublishError`: GitHub API 오류(`GithubException`)와 네트워크 오류(`requests`·`urllib3`)만, `Publisher._with_repo`가 토큰을 지워 바꿈)는 저장한 글의 경로(`markdown_path`·`s3_uri`)를 그대로 둔 채 실행을 `failed`로 만들고 원인을 `pr_error`에 남깁니다(2.3절). 그 밖의 예외(코드 결함)는 바꾸지 않고 올려 실행의 일반 오류로 traceback과 함께 기록합니다(종료 코드 1). 기준 브랜치가 이미 같은 글을 바이트 그대로 갖고 있으면 실패가 아니라 `pr_url` 없는 성공이며, 경고("No blog PR: the blog's base branch already has this post unchanged.")를 남깁니다. 로컬 CLI는 5(`EXIT_PR_FAILED`)로, Batch worker는 실패 알림을 보낸 뒤 10으로 끝납니다.

다시 생성한 글이 바꿀 블로그 글은 파이프라인이 front matter를 만들기 전에 정합니다(`application/run.py::find_published_post` → `Publisher.find_published`). 실행 시작 때 읽은 기준 브랜치의 글 목록(`_posts/` 바로 아래, `domain/conventions.py::BlogPost`)에서 다음 순서로 찾습니다.

1. 제목 슬러그가 같고 글 유형(`categories[0]`)도 같은 글. 종류(요약은 `-summary`)와 정규화한 슬러그로 판단하므로 예전 `slugify`가 남긴 점·이중 하이픈과 120자 절단 슬러그(`gemini-2.5--pushing-…`)도 같은 글입니다.
2. 이 산출물의 브랜치(`<branch_prefix>/<branch_id>`)에서 병합된 PR의 이 도구 커밋(아래 "생성 커밋")이 쓴 글 가운데 기준 브랜치에 아직 있는 글. PR 번호가 큰(나중) 것이 먼저입니다(`BlogBranchSync.merged_posts`). 브랜치 ID는 모델이 고른 제목이 아니라 입력으로 정하므로(리뷰·요약은 버전 없는 arXiv ID, 가이드는 입력 URL, 서베이는 계획의 주제), 제목이 바뀐 재실행도 이전 글을 찾습니다. front matter에 식별 키를 더하지 않고, 이미 게시한 글의 슬러그도 바뀌지 않습니다. 첫 실행의 슬러그는 지금처럼 제목에서 만듭니다. `author_email`이 없으면 이 도구의 커밋을 가릴 수 없으므로 2는 아무것도 찾지 않습니다. 이 방식이 있기 전 브랜치 이름(`paper-reviews/<id>-<시각>`)으로 병합된 글은 1로만 찾습니다.

찾은 글이 있으면 새 글은 그 글의 `date`(UTC), `categories`의 주제(`categories[1]`, 표지는 그 주제를 따름), 번역 짝의 `lang`·`translation_id`를 쓰고(`domain/post_format.py::build_post_meta(published=…)`), 그 글의 파일 이름으로 검증·저장됩니다. Jekyll URL(`/:slugified_categories/:year/:month/:day/:title/`)이 두 값과 파일 이름에서 나오므로 URL이 그대로이고, 다시 만든 가이드의 `date`가 파일 이름 날짜보다 늦어 블로그 lint가 실패하는 일도 없습니다. 글 목록이 없으면(GitHub 미설정, 목록 실패) 찾지 않으며, 목록을 읽지 못한 경우에는 그 사실을 PR 체크리스트에 남깁니다. `GITHUB_TOKEN`이 없으면 2의 PR 조회를 건너뜁니다. PR 목록을 읽지 못하면 새 글로 발행하고 그 사실을 PR 체크리스트에 남깁니다.

`adapters/github/blog_sync.py::BlogBranchSync`는 clone 없이 GitHub API로 커밋합니다.

- 브랜치는 `<branch_prefix>/<branch_id>`로 고정됩니다(리뷰 `review-<id>`, 요약 `summary-<id>`, 가이드 `guide-<URL 해시>`, 서베이 `survey-<주제 slug>`). 같은 입력으로 다시 실행하면 같은 브랜치와 PR을 갱신합니다. 가이드 브랜치는 정규화한 입력 URL(문서와 참고 자료, 쿼리 포함, 프래그먼트 제외) 집합의 해시라 모델이 고른 제목과 무관합니다.
- 열린 PR이 있으면 새 커밋을 브랜치 head 위에 쌓아 PR에서 손으로 고친 다른 파일을 지킵니다. 열린 PR이 없으면(병합, squash 병합, 닫힘) 기준 브랜치에서 다시 시작합니다.
- blob SHA를 로컬에서 계산해 바뀐 파일만 올리고, 내용이 같으면 커밋하지 않습니다. 기준 브랜치가 이미 같은 글을 갖고 있으면 PR을 만들지 않고 None을 돌려줍니다(오류 아님). 저장소 트리는 동기화마다 한 번씩 읽고, 목록이 잘렸으면(`truncated`) 실패합니다.
- 이 브랜치에만 있는 글(브랜치는 산출물 하나의 것이므로, 이전 실행이 어떤 제목으로 썼든 예전 사본입니다)과 그 글들의 번호 이미지 중 이번 실행이 만들지 않은 것은 지웁니다. 단, 그 파일을 건드린 브랜치 커밋이 모두 이 도구의 커밋일 때만 지웁니다. 이 도구의 커밋은 메시지에 `Scholar-Lens-Artifact: <branch_id>` trailer가 있고(trailer가 생기기 전 커밋은 메시지가 `feat: add paper review for '…'` 같은 생성 제목 한 줄뿐인 것), 작성자와 커미터가 설정한 `author_name`·`author_email`인 커밋입니다(`domain/publishing.py::is_generated_message`). 사람이 같은 이름과 이메일로 커밋해도(흔히 본인의 정체성입니다) 메시지가 다르므로 이 도구의 커밋으로 보지 않습니다. 사람이 추가하거나 고친 파일(번역 글 등)은 남깁니다. `author_email`이 없으면 커밋이 토큰 계정 이름으로 들어가 사람의 커밋과 구분할 수 없으므로 아무것도 지우지 않습니다.
- 알려진 한계: 다시 실행한 글의 이미지가 줄어도 기준 브랜치에 있던 남는 번호 이미지는 지우지 않습니다.
- 파일 이름은 발행 단계가 정하고 이 단계는 이름을 바꾸지 않습니다. 기준 브랜치에 같은 슬러그의 글이 다른 이름으로 있거나(실행 시작 때 글 목록이 그 글을 놓침) 바꿀 글이 기준 브랜치에서 사라졌으면, 검증한 이름과 다른 이름으로 올리지 않도록 `PublishError`로 PR을 만들지 않습니다(다시 실행하면 해결).
- 기준 브랜치의 글을 바꾸면 PR 체크리스트에 "Replaces the published post" 항목과 함께 그 글이나 글이 보여 주는 `/assets/images/` 파일을 생성 뒤에 고친 커밋을 하나씩(최신순 10개, SHA·제목·날짜·파일·URL) 넣습니다(`_hand_edits`). 생성 커밋은 위의 이 도구의 커밋이 `<branch_prefix>/` 브랜치의 PR로 기준 브랜치에 들어온 것이며, 경로 이력을 최신부터 읽다가 첫 생성 커밋에서 멈춥니다. 생성 커밋이 없으면(예전 방식으로 올린 글) 모든 커밋을 올립니다. 사람이 생성 PR 브랜치에 직접 push한 수정은 같은 정체성이어도 손으로 고친 커밋으로 올립니다. 이 도구의 PR은 merge commit으로 병합해야 합니다. squash·rebase 병합은 기준 브랜치에 GitHub를 커미터로 한 새 커밋을 만들어 생성 커밋을 찾을 수 없으므로, 그 글의 모든 커밋을 손으로 고친 커밋으로 올립니다.
- 열린 PR이 있으면 제목과 본문을 갱신하고 URL을 돌려줍니다. 본문의 생성 부분은 `<!-- scholar-lens:begin -->`·`<!-- scholar-lens:end -->` 사이에 두고, 갱신은 그 사이만 바꿉니다(`domain/publishing.py::KeptPrText`). 표시 밖에 사람이 쓴 글("### Hand fixes" 같은 절)은 그대로 두고, 체크한 `[x]` 항목은 글자(여러 줄 항목은 전체)가 같으면 새 본문에서도 체크합니다. GitHub 웹 편집기가 저장한 CRLF는 LF로 읽습니다. 표시가 없거나(표시 전에 연 PR) 깨진 본문은 도구의 글과 사람의 글을 확실히 가를 수 없으므로 지우지 않습니다. 새 생성 부분 아래에 "Previous description" 줄과 함께 옛 본문 전체(남은 표시는 뺌)를 두고, 체크는 옛 본문 전체에서 옮깁니다. 다음 재실행부터는 표시가 하나이므로 그 옛 본문도 표시 밖 글로 남습니다. 전체 본문은 `PR_BODY_MAX_CHARS` 안에 둡니다. 체크리스트는 남길 글을 뺀 자리(최소 20,000자)에 맞춰 자르고, 그래도 넘으면 남길 글의 끝을 자르고 그렇다고 적습니다. 클라이언트는 30초 제한 시간과 `GithubRetry(total=3)`을 쓰고, 오류 메시지에서 토큰을 지웁니다.

PR 본문(`build_pr_body`)에는 논문 ID, PDF URL, 파싱 방식, 글자 수, 저장소, 블로그에 아직 없는 새 태그가 들어가고, 발행 때 검토 메모·규칙 위반·검증 warning 체크리스트가 붙습니다(`domain/publishing.py::with_review_checklist`). 같은 항목은 한 번만 넣고, PR에만 나오는 발행 단계 메모(바꿀 글, 옮길 손 수정)를 맨 앞에 둡니다. 항목 하나는 `CHECKLIST_ITEM_MAX_CHARS`(300자)까지만 보이고 "…"로 끝납니다(공개 가이드 세 편의 항목은 2,123자까지 있었음). 본문이 `PR_BODY_MAX_CHARS`(60,000자, GitHub 한도 65,536자)를 넘게 하는 항목은 빼고 개수만 적습니다(작업 결과의 `warnings`에는 잘리지 않은 항목이 모두 남음). 차단 문제는 빼지 않습니다. 근거 장부 엔진의 섹션 메모는 개요의 제목이 아니라 글에 보이는 `## ` 제목으로 섹션을 가리킵니다.

## 8. LLM 런타임

### 8.1 모델과 호출

`sections` 엔진과 보조 단계(그림 분석, 속성·인용 추출, 코드 분석, 가이드 관련성·분류, 서베이 계획·마무리)는 `adapters/bedrock/chat_models.py::BedrockLanguageModelFactory.get_model`이 만드는 `ChatBedrockConverse`로 호출하고, 근거 장부 엔진은 `adapters/bedrock/strands_models.py`의 Strands 모델로 호출합니다(4.5절). 팩토리는 리전별 inference profile을 찾아 캐시합니다. 프로필 조회 자체가 실패하면 기본 ID로 대체하지 않고 오류를 냅니다. 모델 특성은 `domain/model_registry.py`의 레지스트리에 있습니다.

| 모델 | 단계 기본값 |
| --- | --- |
| Claude Opus 5.5 | 리뷰 계획·집필·검수·편집·마무리, 요약, 가이드 개요·작성·평가, 서베이 개요·작성·평가 |
| Claude Sonnet 5.5 | 인용 추출, 근거 장부 엔진의 읽기(가이드 `synopsis_model_id`, 서베이 `card_model_id`) |
| Claude Haiku 5.5 | 그림 분석, 속성 추출, 인용 요약, 코드 분석, 가이드 관련성·분류 |
| Claude Fable 5.1 | 선택 사항 |

`model_family: gpt`(기본값 `claude`)는 OpenAI 모델로 바꿉니다(`domain/model_registry.py::FAMILY_EQUIVALENTS`). 설정에 적었든 기본값이든 Claude 5.5 Opus는 GPT-6.2 Astra, Sonnet은 GPT-6.2 Sol, Haiku는 GPT-6 Luna가 되고, 그 밖의 모델 ID(이전 Claude, 특정 GPT)는 그대로 둡니다. 등록한 GPT 모델은 GPT-6.3 Astra, 6.2 Astra, 6.2 Sol, 6.1 Terra, 6 Luna이고 가격은 Bedrock Global CRIS 표준 요금입니다(272K 입력 토큰을 넘으면 긴 프롬프트 요금). GPT-6.3 Astra는 새 계정에 토큰 할당량이 0이라 기본 대응에서 빼 두었고, 할당량을 받은 뒤 모델 ID로 직접 지정합니다. bedrock-runtime의 GPT는 교차 리전 프로필(`global.`·`us.`)로만 호출하고, 응용 추론 프로필(비용 태그)은 Converse에서 씁니다.

GPT 모델(`reasoning_effort_field`)에는 effort를 `reasoning.effort`로 보내고(항상 추론하며 low·medium·high·xhigh·max를 받음) temperature와 Anthropic 필드는 보내지 않습니다. CountTokens를 지원하지 않으므로 긴 입력은 글자 수 추정(`_FALLBACK_CHARS_PER_TOKEN`)으로 자릅니다. 캐시 지점은 보내지만 GPT는 무시하고 Bedrock이 접두어를 암묵적으로 캐시합니다(쓰기·읽기 토큰은 따로 보고되며 입력 요금의 1.25배·0.05배로 셈). Strands의 캐시 설정은 GPT에 쓰지 않고, 응용 추론 프로필 ARN으로 부를 때도 추론 기록 재전송 규칙은 원래 모델 기준으로 정합니다(GPT는 자기 `reasoningText`를 다시 받지 않음). `uses_adaptive_thinking` 모델(위 네 Claude 모델 모두)에는 설정한 effort(`output_config.effort`)를 보내고, 사고를 켠 호출(`enable_thinking`)에는 `thinking: {type: adaptive}`도 보내며, temperature는 보내지 않습니다. 구형 모델은 `budget_tokens` 방식을 씁니다. 호출당 출력 상한 기본값은 64,000토큰(`DEFAULT_MAX_TOKENS`)입니다.

### 8.2 재시도와 제한 시간

재시도는 호출 경로마다 한 계층이 소유합니다. LangChain 경로(아래)와 Strands 경로(4.3절 끝: botocore 재시도 1회 + 응답 스트림 안의 스로틀을 다루는 Strands 재시도)는 서로 겹치지 않습니다. LangChain 경로에서 botocore는 standard 모드에서 1회만 시도하고(연결 30초, 읽기 3600초: 비스트리밍 호출이 출력 128k 토큰을 끝까지 생성하는 시간), `adapters/retry.py::RetryableBase._retry`가 tenacity로 요청 제한, 5xx, 연결·읽기 시간 초과만 지수 백오프로 재시도합니다(`backoff_wait`: n번째 대기는 `min(30·2^(n-1), 120)`초의 절반에서 전부 사이에서 무작위로 정해, 함께 스로틀된 호출이 상한에서도 흩어져 다시 시도. 네 번 대기의 합은 평균 약 250초, 최소 165초로 이전의 약 330초보다 짧음). 읽기 시간 초과는 긴 생성 전체를 다시 과금하므로 한 번만 재시도합니다. AccessDenied, ValidationException, ResourceNotFound, 예산 초과, 입력 검증 오류는 바로 실패합니다. `sections_engine/batch.py::BatchProcessor`(코드 분석 일괄 처리)는 실패한 항목만 다시 처리합니다.

### 8.3 예산과 비용

`adapters/bedrock/usage.py::TokenUsageTracker`가 콜백으로 모든 호출의 토큰을 모델별로 모으고, 레지스트리의 1M 토큰당 단가로 비용을 추정합니다(`estimated_cost_usd`). 단가는 Anthropic 목록가이며 Bedrock 청구액과 다를 수 있습니다. `TokenBudgetGuard`는 단계마다 `max_total_tokens`와 추정 비용 상한(`explanation.max_cost_usd`, `summary.max_cost_usd`)을 검사해 넘으면 `TokenBudgetExceeded`로 멈춥니다. 멈춤 메시지는 올릴 설정과 재개 방법을 알립니다(`domain/usage.py::cost_ceiling_message`). 서베이 계획의 `survey.max_total_tokens`는 소프트 상한입니다. 상한에 이르면 수정 호출을 건너뛰고, 하드 상한(소프트 상한의 1.5배, `domain/constants.py::HARD_BUDGET_MULTIPLE`)을 넘으면 중단합니다(두 검사 모두 `TokenBudgetGuard`의 `_over_soft_token_budget`, `_enforce_hard_token_budget`, 4.3절). 근거 장부 엔진(가이드, 서베이 쓰기, 4.5절)은 토큰 대신 호출마다 추정 비용을 검사해, `tech_guide.max_cost_usd`, `survey.write_max_cost_usd`를 넘으면 `TokenBudgetExceeded`로 멈춥니다(`adapters/bedrock/usage.py::TokenUsageTracker._count`). 비용 지표는 실행이 끝날 때 한 번 보내므로, 비용 경보(11절)는 이미 쓴 비용을 알릴 뿐 실행을 멈추지 못합니다. 실행 중 상한은 위 토큰 예산과 비용 상한이 맡습니다.

## 9. 설정 참조

`scholar_lens/configs/config.yaml`을 `configs/config.py::Config.load`가 읽습니다. 모든 섹션은 `extra="forbid"`라 모르는 키는 오류입니다. AWS 안에서 파일이 없으면 실패하고, 로컬에서는 기본값을 씁니다. 키별 기본값과 설명은 `config-template.yaml`의 주석이 정본이고, 이 문서에서는 동작에 영향이 큰 것만 짚습니다.

- `resources.s3_bucket_name`: 글·이미지·결과 매니페스트 버킷. 미리 만들어 둔 버킷이어야 하며 배포에 필수입니다. 없으면 `status`는 저장된 결과 없이 Batch 상태만 보여 줍니다.
- `resources.github.*_category`: `categories[0]`이 되므로 블로그 spec의 `types`에 있어야 합니다.
- `explanation.max_synthesis_attempts`·`max_edit_rounds`: 리뷰 `sections` 엔진의 호출 수와 비용을 정하는 반복 상한입니다.
- `explanation.max_cost_usd`·`summary.max_cost_usd`(리뷰 $40, 요약 $12): 리뷰·요약의 비용 상한입니다(sections 엔진, 4.4절). 없앤 근거 장부 리뷰·요약 엔진의 키(`engine`, `reader_model_id`, `min_total_chars`, `max_total_chars`, `chars_per_reader`)는 두 섹션 모두 경고와 함께 무시합니다(ADR 0005).
- `tech_guide.max_sources_read`(40), `min_total_chars`·`max_total_chars`(25,000·45,000, 하한 ≤ 상한), `max_cost_usd`($60): 가이드가 읽는 페이지 수, 글 길이와 비용 상한입니다(4.2절).
- `survey.min_papers`·`max_papers`(기본 6·25, `max_papers` ≤ `candidate_pool`), `candidate_pool`(60): 서베이 논문 수 범위와 후보 수집 범위입니다(4.3절).
- `survey.chars_per_core_paper`·`chars_per_supporting_paper`(3,000·800), `min_total_chars`·`max_total_chars`(20,000·70,000, 하한 ≤ 상한), `write_max_cost_usd`($60): 서베이 글 길이와 쓰기 단계의 비용 상한입니다(4.3.1절). `resources.github.survey_category`는 블로그 규칙의 유형이어야 합니다.

### 환경 변수

키 목록과 용도는 `.env.template`이 정본입니다. Batch에서는 같은 비밀값을 SSM에서 읽고(`RUN_SECRETS`), `TOPIC_ARN`은 스택이 주입합니다.

## 10. 인프라

`scripts/deploy_infra.py`의 CDK(Python) 스택 두 개입니다. `cdk.json`은 `poetry run python scripts/deploy_infra.py`를 실행하고, 배포는 `cdk deploy --all`입니다. `PaperReviewStack`(기본 리전)이 아래 리소스를, `BedrockProfilesStack`(Bedrock 리전, `bedrock_region_name`이 있을 때)이 비용 할당용 응용 추론 프로필을 만듭니다.

- **네트워크**: 기존 VPC를 쓰거나 NAT 게이트웨이 1개인 VPC를 만듭니다. 새로 만들면 S3 게이트웨이 엔드포인트를 붙입니다. 보안 그룹은 443 아웃바운드만 엽니다.
- **Batch**: 작업 정의 하나(`<project>-<stage>-worker`). 명령은 `JOB_COMMAND`이고 메모리는 8 GiB, 시간 제한은 3시간입니다. 시도는 최대 3회(재시도 2회)지만 재시도는 호스트가 사라진 경우(`Host EC2*` 사유)에만 하며, 나머지는 바로 종료합니다. 컴퓨팅 환경은 온디맨드 하나이고, `update_to_latest_image_version`이 켜져 있어 인프라를 갱신할 때(`cdk deploy --all`) 최신 ECS 최적화 AMI로 바꿉니다. 스팟 회수는 작업 전체를 다시 실행해 Bedrock 비용을 반복하므로, 아끼는 EC2 비용보다 손해가 큽니다. 실행 템플릿은 IMDSv2(hop limit 1)를 강제하고, 루트 볼륨(`/dev/xvda`, 30 GiB gp3)을 AWS 관리형 EBS 키로 암호화합니다. 컴퓨팅 환경은 실행 템플릿의 최신 버전 번호를 지정하므로, 템플릿이 바뀌면 `cdk deploy --all`가 컴퓨팅 환경을 교체 없이 인프라 갱신합니다.
- **IAM**: 작업 역할, 실행 역할, 인스턴스 역할을 분리합니다. 실행 역할에는 관리형 정책 없이 이미지 자산의 ECR 저장소 pull과 작업 로그 그룹 쓰기만 붙습니다(CDK가 생성). 작업 역할 권한은 다음과 같습니다.
  - Bedrock 호출과 CountTokens. 대상은 모델 레지스트리에 있는 공급자(`anthropic`, `amazon`, `cohere`)의 foundation model과 계정의 inference profile
  - inference profile 조회(`ListInferenceProfiles`, `GetInferenceProfile`). 리소스 수준 ARN이 없어 `Resource: *`이고 `aws:RequestedRegion`을 기본·Bedrock 리전으로 제한
  - S3 접두어 Get/Put과 버킷 전체 `s3:ListBucket`(조건 없음: 선택 파일인 번역 지침이 없을 때 403이 아니라 404로 보여야 하므로). 그래서 공유 버킷이면 다른 프로젝트의 키 이름이 보입니다(읽기·쓰기는 접두어 안으로 한정). 전용 버킷이 바람직하고, 공유 버킷은 이 노출을 감수하고 씁니다. `s3:PutObjectAcl`은 주지 않습니다(업로드는 항상 비공개)
  - SNS 게시와 토픽 KMS 키 사용
  - `cloudwatch:PutMetricData`(`ScholarLens` 네임스페이스 조건)
  - SSM 비밀값 8개 읽기(`RUN_SECRETS`)
  - 스택의 AgentCore Code Interpreter 세션 시작·호출·종료(그 인터프리터 하나)
  - AgentCore Web Search 호출(`InvokeWebSearch`). 대상은 `tech_guide.web_search_region`의 관리형 도구 `web-search.v1` 하나이고, `tech_guide.web_search`에 `agentcore`가 없으면 붙지 않음
- **SSM**: 스택은 `batch-job-queue`, `batch-job-definition`(String)을 씁니다. 비밀값(SecureString)은 CloudFormation이 만들 수 없으므로 `scripts/put_secrets.py`로 따로 기록합니다(이름을 주면 그 비밀값만). `cdk synth`/`diff`는 비밀값을 건드리지 않습니다. 실행 시 기록되지 않은 비밀값(`ParameterNotFound`)은 조용히 건너뜁니다. 권한·KMS 오류나 SDK 재시도 뒤에도 남은 스로틀처럼 다른 이유로 읽지 못하면, 비용이 들기 전에 실행을 실패시킵니다. 그대로 진행하면 검색 공급자나 API 키가 빠진 채 글이 조용히 나빠지기 때문입니다.
- **비용 할당**: 모든 리소스에 `ProjectName`, `Stage`, `CostCenter`, `ManagedBy` 태그를 붙이고 Batch 인스턴스·볼륨에도 실행 템플릿으로 전파합니다. `BedrockProfilesStack`은 산출물 종류(`domain/cost_allocation.py::ARTIFACT_KINDS`)와 설정이 쓰는 모델(global 교차 리전 프로필)의 조합마다 응용 추론 프로필(`<project>-<stage>-<kind>-<model>`, `application_profile_name`)을 만들고 `Kind` 태그를 더합니다. `runtime.run_job`이 실행의 종류를 `cost_allocation`으로 정하고, 모델 팩토리가 그 이름의 프로필 ARN으로 호출합니다(`adapters/bedrock/chat_models.py::_allocated_profile`, 목록 조회는 프로세스마다 한 번). 프로필이 없거나 조회가 실패하면 시스템 프로필로 호출하므로 실행은 막히지 않고 태그만 빠집니다. 사용량 기록과 가격은 ARN이 아니라 원래 모델로 남깁니다(`domain/model_registry.py::profile_source`). 작업 역할은 계정의 `application-inference-profile/*` 호출도 허용합니다.
- **설정 파일**: 이미지에는 배포하는 체크아웃의 `scholar_lens/configs/config.yaml`이 들어갑니다. 설정을 고치면 `cdk deploy --all`을 다시 해야 Batch에 반영됩니다. `scripts/deploy_infra.py::check_deployable`은 이 파일이나 `s3_bucket_name`이 없으면 배포를 멈춥니다. `source_revision`은 이미지에 들어갈 파일(`IMAGE_SOURCES`, `.dockerignore` 허용 목록을 포함함을 테스트가 확인)에 커밋하지 않은 변경이 있으면 모든 `cdk` 명령(`cdk diff` 포함)을 멈추고(dev에서는 `SCHOLAR_LENS_ALLOW_DIRTY_DEPLOY=1`이면 리비전 끝에 `+dirty`를 붙여 진행. prod는 이 설정과 상관없이 멈추고, prod의 모든 `cdk` 명령은 네트워크로 원격 기본 브랜치를 읽음), prod 배포는 HEAD가 원격 기본 브랜치(원격의 `HEAD`, `git ls-remote --symref`)의 끝일 때만 진행합니다. 리비전은 이미지 파일을 마지막으로 바꾼 커밋이라 그 밖의 파일(문서, 테스트, 스크립트, README)만 바꾼 커밋은 이미지를 다시 만들지 않습니다. 얕은 복제에서는 배포를 멈춥니다. 리비전은 모든 `RUN` 뒤에 `SCHOLAR_LENS_REVISION` 환경 변수와 OCI 리비전 라벨로 들어가고, 작업 정의의 같은 환경 변수와 작업 결과의 `revision`에도 남습니다. 작업 정의에는 이미지에 들어간 `config.yaml`의 SHA-256 앞 12자(`SCHOLAR_LENS_CONFIG_SHA`)도 남습니다. `scripts/deployed_revision.py`(읽기 전용)는 작업 정의의 리비전·설정 요약값과 체크아웃의 것을 비교해 하나라도 다르면 1로 끝납니다. 최종 이미지는 그 층을 빌드할 때 Debian 패키지를 `apt-get upgrade`로 올립니다(빌드 캐시에 남은 층은 그때의 패키지를 그대로 씁니다). 기반 이미지는 `python:3.12-slim-bookworm`입니다. 2026-12-17에 trixie로 바꿔 ECR 기본 스캔을 비교했더니 HIGH 14·CRITICAL 2(perl 2건)로 bookworm(HIGH 14, CRITICAL 0)보다 나빠 되돌렸습니다. `cdk` 명령에는 `resources.profile_name`과 같은 `--profile`을 넘깁니다.
- **알림**: KMS 암호화 SNS 토픽(SSL 강제)에 이메일을 구독합니다. 토픽 정책은 이 계정의 CloudWatch 경보(`aws:SourceAccount`·`aws:SourceArn` 조건)와 실패 규칙 하나의 EventBridge 게시만 허용합니다. EventBridge 대상이 자동으로 만드는 허용은 조건이 없으므로, 그 규칙이 아닌 게시를 막는 Deny 문을 따로 둡니다. 토픽 KMS 키의 EventBridge 허용은 CDK가 만든 그대로입니다.

## 11. 관측성

- **로그**: `entrypoints/logs.py`가 stderr로 쓰고, 로컬에서는 `logs/`에도 남깁니다(`SCHOLAR_LENS_LOG_FILE=0`이면 남기지 않으며, 테스트가 이 값을 씁니다). 모델 호출마다 `llm_usage` JSON 한 줄(단계, 모델, 입력·출력·캐시 읽기·캐시 쓰기 토큰, 비용, 지연, 성공 여부, 프롬프트·응답 본문 없음)을, 모든 실행 끝에 `run_metrics` 한 줄(종류, 성공, 토큰, 호출 수, 비용, 시간)을 남깁니다. 단계는 `domain/usage_context.py::usage_stage`가 정하며(파이프라인의 주요 메서드에 `@staged`, 절 반복의 평가·수정·표적 수정에 `review`·`revise`·`fix`, 본문·TL;DR·요약의 사실 검사와 그 수정에 `body_check`·`claim_check`·`claim_fix`, 남은 문장을 하나씩 고쳐 쓰는 호출에 `claim_resolve`), 단계 밖의 호출은 `unstaged`입니다.
- **사용량과 비용 보고**: `JobResult.usage`(`domain/usage.py::RunUsage`)가 단계별·모델별 호출 수, 실패 호출 수, 토큰(캐시 포함), 비용과 가격표 버전(`domain/model_registry.py::PRICE_VERSION`)을 담아 결과 매니페스트에 남습니다. 캐시 토큰은 쓰기를 입력 단가의 1.25배로, 읽기를 모델별 배수(대부분 0.1배, Opus 5.5는 0.05배, Fable 5.1은 0.025배)로 계산합니다. `costs` 명령(`application/use_cases/costs.py`)은 기간 안 매니페스트를 종류·단계·모델·날짜별로 묶고(실패·거부 실행의 비용을 따로 표시, 단계별 사용량이 없는 예전 매니페스트는 `unrecorded`), `--billed`이면 Cost Explorer에서 `ProjectName` 태그 값이 `resources.project_name`인 리소스의 비혼합 비용을 서비스별로 더합니다(`adapters/aws/billing.py::CostExplorerBilling`, 기간은 날짜 단위로 넓힘). 태그 값은 `resources.project_name`입니다(스택이 붙이는 값과 같음). 스택 리소스와 종류별 응용 추론 프로필(10장)에 모두 `ProjectName` 태그가 붙으므로, 프로필을 거친 Bedrock 호출도 청구액에 들어갑니다. 프로필이 없거나 조회에 실패해 시스템 프로필로 호출한 사용분은 태그가 없어 빠집니다. 태그가 청구 데이터에 나타나려면 Billing 콘솔에서 `ProjectName`(종류별로 나눠 보려면 `Kind`도)을 비용 할당 태그로 활성화해야 하며, 활성화 이후 사용분부터 집계됩니다.
- **지표**: `adapters/aws/metrics.py::MetricsEmitter.emit_run`이 `ScholarLens` 네임스페이스에 `InputTokens`, `OutputTokens`, `TotalTokens`, `LLMCalls`, `EstimatedCostUSD`, `DurationSeconds`, `Success`, `Failure`를 `Mode` 차원으로(경보가 보는 `EstimatedCostUSD`는 차원 없이 한 번 더), 단계별 `StageCostUSD`, `StageTokens`, `StageCalls`, `StageFailedCalls`를 `Mode`·`Stage` 차원으로 보냅니다(AWS 안에서만). SNS 실행 알림에는 비싼 단계 상위 3개가 들어갑니다.
- **경보**:
  - 1시간 추정 비용 합계가 가장 큰 실행당 상한(`max_cost_usd`)의 두 배를 넘을 때(`scripts/deploy_infra.py::cost_alarm_usd`, 기본 설정에서 120달러), 경보 1개. 한 실행의 비용은 그 상한이 막으므로, 이 경보는 한 시간에 상한 가까운 실행이 셋 이상 끝나는 식의 실행 횟수 급증을 잡습니다. 지표는 실행이 끝날 때 보내므로 진행 중인 실행을 멈추지 못하고, SIGTERM으로 끝난 실행(시간 초과, 취소)의 비용은 들어가고, SIGKILL이나 호스트 소실로 끝난 실행의 비용만 빠집니다(2.3절). 지표는 AWS 안에서만 보내므로 이 경보는 Batch 실행만 다루고, 로컬 실행 비용은 `JobResult.estimated_cost_usd`와 `run_metrics` 로그로만 확인합니다
  - 월 비용 예산(`resources.monthly_budget_usd`, `email_address`가 있을 때만): `ProjectName` 비용 할당 태그로 묶인 비용 전체(로컬 실행의 Bedrock 호출 포함)를 AWS Budgets가 보고, 실제 비용이 80%·100%를 넘거나 예측이 100%를 넘으면 메일을 보냅니다(`scripts/deploy_infra.py::PaperReviewStack._create_budget`). 같은 태그에 비용 이상 탐지 모니터(Cost Anomaly Detection)를 두고, 예산 하루치(월 예산의 30분의 1) 이상인 이상을 하루 한 번 메일로 알립니다. 둘 다 Cost Explorer 데이터라 하루쯤 늦습니다.
  - EventBridge의 Batch `FAILED` 이벤트를 SNS로 전달. 앱이 직접 알리고 종료 코드 10·11로 끝난 작업은 제외하고, 그 밖의 종료 코드(시간 초과·중단 143, OOM·비정상 종료, worker 실행 전 Python·인자 오류 1·2, 알림 실패 4)와 종료 코드가 없는 경우(호스트 유실)는 알림. 이 규칙의 SNS 전달이 실패하면(`FailedInvocations`) 경보 하나가 같은 토픽으로 알림
  - 실행 결과는 앱 알림과 이 규칙이 다루므로 로그 `ERROR` 경보는 두지 않습니다. 실행을 멈추지 않는 문제는 warning 로그로 남깁니다. 결과에 남는 경고는 알림에 모두 적고(PR 생성 실패는 경고가 아니라 실패로 알림), 알림·매니페스트 저장 실패는 로그에만 남습니다(실패 실행의 알림 실패는 위의 종료 코드 4로 보고). 성공한 실행의 알림이 실패하면 작업은 0으로 끝나 아무도 알리지 않지만, 결과 매니페스트가 있어 `status`로 결과를 볼 수 있습니다.
- **결과 매니페스트**: 원격 실행의 최종 상태는 S3 매니페스트와 `status` 명령으로 확인합니다.

## 12. 테스트와 CI

테스트는 `tests/unit/`(domain과 가짜 포트를 쓰는 application)과 `tests/integration/`(어댑터의 스텁·녹화 응답·moto, 엔트리포인트, 조립 지점, 끝에서 끝까지 실행)으로 나뉘고 모두 AWS·네트워크 없이 돕니다. 공용 `tests/conftest.py`가 루프백이 아닌 소켓 연결과 arXiv 속도 제한 대기를 막고(코드가 막힌 연결의 오류를 삼켜도 그 테스트는 실패하며, 막힌 연결의 처리를 확인하는 테스트만 `blocked_network` 표시로 예외), 테스트용 AWS 키를 강제로 씁니다. AWS는 moto, HTTP는 `responses`·httpx MockTransport, GitHub는 가짜 저장소 객체로 대신합니다. 파일 이름은 대체로 대상 모듈을 따릅니다(`test_<module>.py`). `tests/integration/test_e2e_pipeline.py`는 실제 모델이 내는 결함을 섞은 가짜 출력이 블로그 규칙을 통과하는 글이 되는지, 고칠 수 없는 글은 막히는지 봅니다. `tests/fixtures/blog_defects/`의 블로그 결함 원본은 error, 수정본은 통과해야 합니다. `tests/integration/test_infra_contract.py`는 가짜 계정으로 CDK를 synth해 작업 명령, 재시도 규칙, 실패 알림 규칙, IAM 범위, 실행 템플릿 루트 볼륨 암호화를 CLI·지표 이름과 대조합니다.

CI는 Action을 커밋 SHA로 고정하고, 새 PR 실행이 같은 PR의 이전 실행을 취소합니다(`main` push는 취소하지 않음). `ci.yml`(`main` push, 모든 PR, 매주 월요일 일정 실행: 마지막 push 뒤 공개된 취약점도 `pip-audit`이 잡도록)은 `scripts/check.sh`로 lint(ruff, black `--check`, `scholar_lens`·`scripts`·`eval`의 mypy, domain·application의 mypy `--strict`, 계층 계약 `lint-imports`: 1.1절)와 Python 3.12·3.13·3.14 테스트(커버리지 기준은 `scripts/check.sh`)를 돌리고, 설치한 의존성의 취약점 검사(`pip-audit`, 필수 검사가 아님: 수정판이 없는 새 권고가 관계없는 PR을 막지 않도록 하고 매주 일정 실행과 Dependabot 보안 업데이트로 잡음), Batch 이미지 빌드와 이미지 안 import 확인(PyMuPDF(`pymupdf`), 조립 지점과 모든 유스케이스), 잘못된 워커 요청이 JSON과 종료 코드 11로 끝나는지 확인, 브랜치 보호가 요구하는 CDK synth(`scripts/ci_synth_check.py`)를 실행합니다. `post-conventions.yml`은 기준 명세와 기준 블로그의 파일을 비교하는 관리자용 선택 검사입니다(`scripts/check_post_conventions.py`). 변경 때와 매주 월요일에 돌고, 저장소 변수 `BLOG_REPO`가 없으면(포크) 일정 실행을 포함해 모든 이벤트에서 `::notice::`를 남기고 건너뜁니다. 토큰이 있는데 블로그 파일이 없으면(404) 실패하고, 토큰이 없으면 비공개 저장소와 구분할 수 없어 건너뜁니다. `workflow-lint.yml`은 체크섬을 검증한 actionlint로 워크플로를 검사하고, Dependabot은 GitHub Actions와 pip를 매주 확인합니다. 기본 이미지는 `ARG`로 지정하므로 Dependabot이 갱신하지 않습니다.

Docker 이미지(`Dockerfile`)는 `python:3.12-slim` 기반 2단계 빌드입니다. 의존성은 `poetry.lock`에서 `--only main`으로 설치하고, 런타임에는 `git`, `tzdata`, `fonts-dejavu-core`(SVG 그림 래스터화용 글꼴)를 더하고 `TZ=UTC`로 로그 시각을 맞추며(글 날짜는 원래 UTC로 계산), NLTK `punkt_tab`을 빌드 때 받아 `NLTK_DATA`로 지정하고 non-root로 실행합니다. `.dockerignore`는 허용 목록 방식이라 `pyproject.toml`, `poetry.lock`, `assets/post_conventions.yml`, `scholar_lens/`만 빌드 컨텍스트에 들어갑니다.

## 13. 확장 지점

- **새 산출물 종류**: `domain/jobs.py::ArtifactKind`, `domain/validation.py::ArtifactKind`(글을 발행하는 종류만), `entrypoints/runtime.py::_KIND_LABELS`에 값을 더하고(`cli.py::_raw_kind`는 `ArtifactKind`에서 읽음), 파이프라인 모듈을 만들어 `bootstrap.py::run_use_case`에서 분기하며, `domain/validation.py`에 그 종류의 규칙을 정합니다.
- **새 모델**: `domain/constants.py::LanguageModelId`와 `domain/model_registry.py`의 레지스트리(컨텍스트, 출력 상한, thinking 방식, 단가)에 추가합니다.
- **새 검색 제공자**: `adapters/web/research.py::WebSearchProvider`를 구현하고 `bootstrap.py::build_search_provider`에 연결합니다.
- **블로그 규칙 변경**: 블로그의 `_data/post_conventions.yml`을 고칩니다. 기준 블로그라면 `assets/post_conventions.yml`에도 같은 내용을 복사합니다. 새 규칙 종류가 필요하면 `domain/conventions.py`의 모델과 `domain/validation.py`에 함께 추가합니다.
