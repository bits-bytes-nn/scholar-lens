"""Mirror one published post (+ its images) onto a blog branch and PR.

The GitHub side of :class:`~.publisher.Publisher`: Git Data API commits on a
deterministic branch, the posts that branch published, and cleanup of files an
earlier run of the same artifact left on the branch.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from github import GithubException, InputGitAuthor
from github import InputGitTreeElement as TreeElement

from scholar_lens.domain.constants import LocalPaths
from scholar_lens.domain.markdown.front_matter import split_front_matter
from scholar_lens.domain.post_names import post_slug, same_post
from scholar_lens.domain.publishing import (
    BLOG_IMAGE_REF,
    BLOG_IMAGES_DIR,
    KeptPrText,
    PublishError,
    PublishRequest,
    generated_commit_message,
    has_generated_trailer,
    is_generated_message,
    is_post_file,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from github.Repository import Repository


class GithubSettings(Protocol):
    """The blog repository settings the GitHub adapters read (the run
    configuration's ``resources.github``)."""

    @property
    def repo_name(self) -> str | None: ...

    @property
    def base_branch(self) -> str: ...

    @property
    def branch_prefix(self) -> str: ...

    @property
    def author_name(self) -> str: ...

    @property
    def author_email(self) -> str | None: ...


_BLOB_MODE = "100644"
_MAX_HAND_EDIT_NOTES = 10


def _git_blob_sha(data: bytes) -> str:
    """The SHA git (and GitHub) assigns to a blob with ``data``."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class BlogBranchSync:
    """Mirror one post (+ its images) onto a dedicated branch and PR.

    The branch is ``<branch_prefix>/<branch_id>`` — deterministic, so a rerun
    (Batch retry, regenerated post) updates the same branch and PR instead of
    opening a duplicate. While the PR is open, new commits build on the branch
    head, keeping the other files a person changed on it (a hand edit of the
    post itself is replaced, and the PR checklist lists it); otherwise
    (merged, squash-merged or closed) the branch is restarted from the base.
    """

    def __init__(self, repo: Repository, config: GithubSettings) -> None:
        self.repo = repo
        self.config = config

    def _branch(self, branch_id: str) -> str:
        return f"{self.config.branch_prefix}/{branch_id}"

    def merged_posts(self, branch_id: str) -> list[str]:
        """The posts this tool wrote on the artifact's branch in its merged
        pull requests, latest first: the post a rerun replaces after a new
        title gave it another slug. A person's commits on the branch (a
        translation, say) are not the artifact's; without a configured
        identity no commit is the tool's (:meth:`_is_generator_commit`)."""
        if not self.config.author_email:
            return []  # without an identity no commit counts as the tool's
        owner = self.repo.full_name.split("/")[0]
        merged = sorted(
            (
                pull
                for pull in self.repo.get_pulls(
                    state="closed",
                    head=f"{owner}:{self._branch(branch_id)}",
                    base=self.config.base_branch,
                )
                if pull.merged_at is not None
            ),
            # One pull request per branch is open at a time: the newest
            # number is the latest merged.
            key=lambda pull: pull.number,
            reverse=True,
        )
        posts: list[str] = []
        for pull in merged:
            for commit in reversed(list(pull.get_commits())):
                if self._is_generator_commit(commit):
                    posts += [
                        f.filename
                        for f in commit.files
                        if f.status != "removed" and is_post_file(f.filename)
                    ]
        return list(dict.fromkeys(posts))

    def sync(self, request: PublishRequest, markdown_path: Path) -> str | None:
        """Commit the post (+ images) on the artifact's branch and return
        its open PR's URL; None when the base branch already has this exact
        post (no commit, no PR)."""
        branch = self._branch(request.branch_id)
        base_sha = self.repo.get_git_ref(f"heads/{self.config.base_branch}").object.sha
        head_ref = self._find_ref(branch)
        open_pull = self._open_pull(branch) if head_ref is not None else None
        parent_sha = base_sha
        restart_from_base = False
        if head_ref is not None:
            head_sha = head_ref.object.sha
            if open_pull is not None and self.repo.compare(base_sha, head_sha).ahead_by:
                parent_sha = head_sha
            else:
                restart_from_base = head_sha != base_sha

        base_tree = self._tree(base_sha)
        parent_tree = base_tree if parent_sha == base_sha else self._tree(parent_sha)
        on_base = {e.path: e.sha for e in base_tree.tree if e.type == "blob"}
        existing = {e.path: e.sha for e in parent_tree.tree if e.type == "blob"}
        files = self._artifact_files(request, markdown_path)
        notes = self._published_notes(request, markdown_path, on_base)
        if parent_sha != base_sha:
            notes += self._branch_hand_edits(
                f"{LocalPaths.POSTS_DIR.value}/{markdown_path.name}",
                parent_sha,
                existing,
            )
        changes = [
            path
            for path, data in files.items()
            if existing.get(path) != _git_blob_sha(data)
        ]
        deletions = [
            path
            for path in self._stale_paths(markdown_path, existing, on_base, files)
            if self._only_generated(path, parent_sha)
        ]

        if changes or deletions:
            elements = [
                TreeElement(
                    path,
                    _BLOB_MODE,
                    "blob",
                    sha=self.repo.create_git_blob(
                        base64.b64encode(files[path]).decode("ascii"), "base64"
                    ).sha,
                )
                for path in changes
            ]
            elements += [
                TreeElement(path, _BLOB_MODE, "blob", sha=None) for path in deletions
            ]
            tree = self.repo.create_git_tree(elements, base_tree=parent_tree)
            commit = self.repo.create_git_commit(
                generated_commit_message(request.commit_message, request.branch_id),
                tree,
                [self.repo.get_git_commit(parent_sha)],
                **self._identity(),
            )
            if head_ref is None:
                self._create_ref(branch, commit.sha)
            else:
                # Fast-forward, except when restarting the branch from base.
                try:
                    head_ref.edit(commit.sha, force=restart_from_base)
                except GithubException as e:
                    if e.status != 422:
                        raise
                    if restart_from_base:
                        raise PublishError(
                            f"GitHub refused to reset branch '{branch}' to the new "
                            f"commit ({e.status}; is the branch protected?)."
                        ) from e
                    raise PublishError(
                        f"Branch '{branch}' moved while this run updated it (another "
                        "push to the branch); rerun to rebuild on top of it."
                    ) from e
            logger.info(
                "Committed %d file(s), removed %d stale file(s) on '%s'.",
                len(changes),
                len(deletions),
                branch,
            )
        elif parent_sha == base_sha:
            logger.warning(
                "'%s' already contains this post unchanged; no pull request needed.",
                self.config.base_branch,
            )
            return None
        else:
            logger.info("Branch '%s' already has this exact content.", branch)
        return self._open_or_update_pull(branch, request, open_pull, notes)

    def _create_ref(self, branch: str, sha: str) -> None:
        try:
            self.repo.create_git_ref(f"refs/heads/{branch}", sha)
        except GithubException as e:
            if e.status != 422:
                raise
            # "Reference already exists": a retried POST whose first attempt
            # succeeded. Move it (fast-forward only; anything else stays an error).
            try:
                self.repo.get_git_ref(f"heads/{branch}").edit(sha, force=False)
            except GithubException as moved:
                if moved.status != 422:
                    raise  # the lookup or the edit failed for another reason
                raise PublishError(
                    f"Branch '{branch}' already exists at a commit this one does not "
                    "fast-forward (another writer moved it); delete the branch or "
                    "rerun."
                ) from moved

    def _find_ref(self, branch: str) -> Any:
        try:
            return self.repo.get_git_ref(f"heads/{branch}")
        except GithubException as e:
            if e.status == 404:
                return None
            raise

    def _tree(self, commit_sha: str) -> Any:
        tree = self.repo.get_git_tree(
            self.repo.get_git_commit(commit_sha).tree.sha, recursive=True
        )
        if tree.raw_data.get("truncated"):
            # A partial listing would hide published posts and stale files.
            raise PublishError("The blog repository tree is too large to list.")
        return tree

    def _published_notes(
        self, request: PublishRequest, markdown_path: Path, on_base: dict[str, str]
    ) -> list[str]:
        """PR notes naming the published post this one replaces and the hand
        edits to it (or its images) since it was generated.

        The publisher named (and validated) the post after the post it
        replaces (:meth:`~.publisher.Publisher.find_published`). A post of
        the same slug under another name, or the replaced post gone, means
        the blog changed since: :class:`PublishError`, as a renamed post
        would not be the one that was validated.
        """
        new_path = f"{LocalPaths.POSTS_DIR.value}/{markdown_path.name}"
        slug = post_slug(markdown_path.stem)
        others = sorted(
            path
            for path in on_base
            if is_post_file(path)
            and path != new_path
            and same_post(post_slug(Path(path).stem), slug)
        )
        if others:
            raise PublishError(
                f"The blog already has this post as `{others[0]}`, which it was "
                "not named after (the blog's post listing missed it); rerun."
            )
        if request.published_path and request.published_path not in on_base:
            raise PublishError(
                f"The replaced post `{request.published_path}` is no longer on "
                f"'{self.config.base_branch}'; rerun."
            )
        if new_path not in on_base:
            return []
        return [
            f"Replaces the published post `{new_path}`.",
            *self._hand_edits(new_path, on_base),
        ]

    def _is_generator_commit(self, commit: Any) -> bool:
        """Whether this tool made ``commit``: its message is a generated one
        (:func:`is_generated_message`) and its author is the configured
        identity; a commit with the trailer needs the identity as committer
        too (a person who amends it under another identity becomes the
        committer; one who shares the tool's identity is not told apart, so
        a dedicated bot address is the safer setting). A commit from
        before the trailer is judged by its author only: Batch committed with
        the container's own git committer (``root@ip-…``). A person may commit
        under the tool's identity (it is often their own), so the identity
        alone never decides. Without an email the identity is the token's
        account, and no commit counts as generated."""
        if not self.config.author_email:
            return False
        identity = (self.config.author_name, str(self.config.author_email))
        git = commit.commit
        if not is_generated_message(git.message):
            return False
        people = (
            (git.author, git.committer)
            if has_generated_trailer(git.message)
            else (git.author,)
        )
        return all((person.name, person.email) == identity for person in people)

    def _branch_hand_edits(
        self, post_path: str, head_sha: str, on_branch: dict[str, str]
    ) -> list[str]:
        """PR notes for the commits on the open PR's branch that touched the
        post after this tool last wrote it there: the rerun's post replaces
        the file whole, so each fix must be re-applied."""
        if post_path not in on_branch:
            return []
        edits = []
        try:
            for commit in self.repo.get_commits(sha=head_sha, path=post_path):
                if self._is_generator_commit(commit):
                    break
                edits.append(commit)
        except GithubException as e:
            return [
                f"Could not list the commits to `{post_path}` on this branch "
                f"({e.status}); check it for hand edits this rerun replaces."
            ]
        notes = [
            "Hand edit on this PR's branch, replaced by this run; re-apply it: "
            f'{c.sha[:7]} "{c.commit.message.partition(chr(10))[0]}" '
            f"({c.commit.committer.date:%Y-%m-%d}): {c.html_url}"
            for c in edits[:_MAX_HAND_EDIT_NOTES]
        ]
        if len(edits) > _MAX_HAND_EDIT_NOTES:
            notes.append(
                f"{len(edits) - _MAX_HAND_EDIT_NOTES} older hand edit(s) to "
                f"`{post_path}` on this branch not listed; see its history."
            )
        return notes

    def _hand_edits(self, post_path: str, on_base: dict[str, str]) -> list[str]:
        """PR notes for the commits on the base branch that touched the
        published post, or an image it shows, after this tool last wrote it
        (every commit when it never did): a rerun replaces the post, so each
        hand fix must be carried over or re-applied."""
        text = self._blob_text(on_base[post_path])
        _, body, _ = split_front_matter(text)
        images = sorted(
            {
                f"{BLOG_IMAGES_DIR}/{name}"
                for name in BLOG_IMAGE_REF.findall(body)
                if f"{BLOG_IMAGES_DIR}/{name}" in on_base
            }
        )
        found: dict[str, tuple[Any, list[str]]] = {}
        try:
            for path in [post_path, *images]:
                for commit in self.repo.get_commits(
                    sha=self.config.base_branch, path=path
                ):
                    if self._is_generator_commit(commit):
                        break  # older commits predate the generated version
                    found.setdefault(commit.sha, (commit, []))[1].append(path)
        except GithubException as e:
            return [
                f"Could not list the commits to `{post_path}` ({e.status}); check "
                "its history for hand edits this rerun drops."
            ]
        if not found:
            return [f"No hand edits to `{post_path}` since it was generated."]
        ordered = sorted(
            found.values(), key=lambda item: item[0].commit.committer.date, reverse=True
        )
        notes = []
        for commit, paths in ordered[:_MAX_HAND_EDIT_NOTES]:
            git = commit.commit
            headline = git.message.partition("\n")[0]
            notes.append(
                "Hand edit since generation, re-apply it if this post drops it: "
                f'{commit.sha[:7]} "{headline}" '
                f"({git.committer.date:%Y-%m-%d}) on {', '.join(paths)}: "
                f"{commit.html_url}"
            )
        if len(ordered) > _MAX_HAND_EDIT_NOTES:
            notes.append(
                f"{len(ordered) - _MAX_HAND_EDIT_NOTES} older hand edit(s) to "
                f"`{post_path}` not listed; see its history."
            )
        return notes

    @staticmethod
    def _artifact_files(
        request: PublishRequest, markdown_path: Path
    ) -> dict[str, bytes]:
        """Repository path -> bytes for the post and its localized images."""
        files = {
            f"{LocalPaths.POSTS_DIR.value}/{markdown_path.name}": markdown_path.read_bytes()
        }
        staged = request.staged_images_dir
        if staged.is_dir():
            for path in sorted(staged.iterdir()):
                if path.is_file():
                    files[f"{BLOG_IMAGES_DIR}/{path.name}"] = path.read_bytes()
        return files

    def _stale_paths(
        self,
        markdown_path: Path,
        branch_files: dict[str, str],
        on_base: dict[str, str],
        new_files: dict[str, bytes],
    ) -> list[str]:
        """Files of earlier runs that exist only on this artifact's branch:
        older copies of the post (any post on it that is not on the base:
        the branch holds this one artifact, under whatever title an earlier
        run gave it) and numbered images this run no longer produces. A post
        or image a person added is kept (:meth:`_only_generated`).
        """
        slug = post_slug(markdown_path.stem)
        branch_only = [
            path
            for path in branch_files
            if path not in on_base and path not in new_files
        ]
        old_posts = [path for path in branch_only if is_post_file(path)]
        slugs = {slug} | {post_slug(Path(path).stem) for path in old_posts}
        own_image = re.compile(
            rf"^{re.escape(BLOG_IMAGES_DIR)}/"
            rf"(?:{'|'.join(re.escape(slug) for slug in sorted(slugs))})-\d+\.(png|jpg|gif)$"
        )
        return sorted(
            [*old_posts, *(path for path in branch_only if own_image.match(path))]
        )

    def _only_generated(self, path: str, head_sha: str) -> bool:
        """Whether every commit that touched ``path`` up to ``head_sha`` is
        this tool's: a file a person added or edited on the branch is never
        removed as stale."""
        commits = list(self.repo.get_commits(sha=head_sha, path=path))
        if commits and all(self._is_generator_commit(c) for c in commits):
            return True
        logger.info("Kept '%s': not (only) written by this tool.", path)
        return False

    def _blob_text(self, sha: str) -> str:
        blob = self.repo.get_git_blob(sha)
        return base64.b64decode(blob.content).decode("utf-8", errors="replace")

    def _identity(self) -> dict[str, InputGitAuthor]:
        """Author/committer from config; without an email GitHub attributes the
        commit to the token's account."""
        if not self.config.author_email:
            return {}
        actor = InputGitAuthor(self.config.author_name, str(self.config.author_email))
        return {"author": actor, "committer": actor}

    def _open_pull(self, branch: str) -> Any:
        owner = self.repo.full_name.split("/")[0]
        for pull in self.repo.get_pulls(
            state="open", head=f"{owner}:{branch}", base=self.config.base_branch
        ):
            return pull
        return None

    @staticmethod
    def _pr_body(request: PublishRequest, notes: list[str], pull: Any) -> str:
        """The PR body: the generated part (marked) replaces only the
        generated part of ``pull``'s current body, keeping a person's text
        around it and their ticks (:class:`KeptPrText`)."""
        kept = KeptPrText.of(pull.body if pull is not None else None)
        return kept.body(request.pr_body_with_checklist(notes, max_chars=kept.room))

    def _open_or_update_pull(
        self, branch: str, request: PublishRequest, pull: Any, notes: list[str]
    ) -> str:
        if pull is not None:
            pull.edit(title=request.pr_title, body=self._pr_body(request, notes, pull))
            logger.info("Updated the existing pull request: %s", pull.html_url)
            return pull.html_url
        try:
            pull = self.repo.create_pull(
                title=request.pr_title,
                body=self._pr_body(request, notes, None),
                head=branch,
                base=self.config.base_branch,
            )
        except GithubException as e:
            # "A pull request already exists": a retried POST whose first
            # attempt opened it. Use that one instead of reporting a failure.
            pull = self._open_pull(branch) if e.status == 422 else None
            if pull is None:
                raise
            pull.edit(title=request.pr_title, body=self._pr_body(request, notes, pull))
        logger.info("Created a pull request: %s", pull.html_url)
        return pull.html_url
