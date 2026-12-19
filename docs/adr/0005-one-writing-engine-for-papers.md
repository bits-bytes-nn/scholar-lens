# 0005. 리뷰·요약은 sections 엔진 하나로 쓴다

> Maintainer design notes, in Korean. The English overview is [architecture.md](../architecture.md); setup is in [getting-started.md](../getting-started.md).

- 상태: 채택
- 대체: ADR 0004(리뷰·요약의 두 엔진)
- 관련: `eval/RESULTS.md` 8–9절, `docs/design.md` 4.4절, `explanation`·`summary`의 `retired_keys`, `domain/jobs.py::JobRequest`

## 배경

ADR 0004는 리뷰·요약에 sections 엔진과 근거 장부 엔진(`engine: evidence`)을 대등한 선택지로 두고, 기본값은 평가로 정하기로 했습니다. 그 뒤 쌓인 근거는 한쪽을 가리킵니다.

- 블라인드 비교(ADR 0002 절차)에서 근거 장부 엔진이 쓴 리뷰·요약은 14쌍을 모두 졌습니다(`eval/RESULTS.md` 8–9절).
- 블로그에 게시한 리뷰·요약 가운데 근거 장부 엔진으로 쓴 글은 없고, 운영 설정도 이 엔진을 고른 적이 없습니다.
- 이 경로는 재개도 되지 않았습니다. 그림 분석과 코드 요약이 실행마다 새로 만든 모델 출력이고 읽기 캐시 키가 그 텍스트를 해시하므로, 다시 실행하면 논문을 다시 읽고 그 뒤 단계를 모두 다시 계산했습니다.
- 두 엔진을 함께 두는 비용(전용 설정 다섯 개, CLI 옵션, 작업 요청 필드, 명세·프롬프트·테스트·문서)은 그대로 남아 있었습니다.

## 결정

- 리뷰와 요약은 sections 엔진(`scholar_lens/sections_engine/`)만 씁니다. 근거 장부 엔진의 논문 경로(`application/paper_engine.py`, `domain/paper/evidence_paper.py`, `domain/prompts/paper_evidence.py`, `domain/specs/paper.py`)를 지웁니다.
- 공통 `PostEngine`과 근거 장부 엔진은 가이드와 서베이를 위해 그대로 둡니다. 논문 엔진으로 공통 동작을 확인하던 테스트는 가이드 엔진으로 옮깁니다(`tests/unit/guide_script.py`).
- 설정의 `explanation`·`summary`에서 `engine`, `reader_model_id`, `min_total_chars`, `max_total_chars`, `chars_per_reader`를 없애고 `retired_keys`에 둡니다. 예전 `config.yaml`은 키마다 경고를 남기고 읽힙니다.
- CLI의 `--engine`과 `JobRequest.engine`을 없앱니다. 대기열에 남은 리뷰·요약 요청이 `"engine": "sections"`(또는 `null`)이면 경고하고 버리며, `"engine": "evidence"`이면 이유를 밝혀 거부합니다. 없는 엔진을 다른 엔진으로 몰래 대신 실행하지 않습니다.

## 결과

- 리뷰·요약의 설정, 테스트, 문서가 한 엔진 기준으로 줄어듭니다.
- 리뷰·요약은 단계를 저장하지 않으므로 다시 실행하면 처음부터 돌고, `--fresh`는 효과가 없습니다(실행이 PR 메모로 알림).
- `PostEngine.covered_documents`(출처의 모든 절을 다뤄야 하는 종류의 훅)는 지금 쓰는 종류가 없습니다. 훅과 그 검사는 공통 엔진의 동작으로 남기고 테스트로 지킵니다. (2026-12-19 갱신: 쓰는 종류가 없는 이 훅과 원문 절 검사, TL;DR 핵심 대상(`TargetKind.headline`), `fixed_titles`, `KindSequence`를 지웠습니다. 필요한 종류가 생기면 그 종류와 함께 다시 만듭니다.)
- 근거 장부 방식으로 논문 글을 다시 시도하려면 이 ADR을 대체하는 새 결정과 평가 결과가 필요합니다.
