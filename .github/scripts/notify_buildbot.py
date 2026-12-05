#!/usr/bin/env python3
"""Forward an authenticated GitHub push event to Buildbot's GitHub change hook.

GitHub Actions' push payload omits per-commit file lists, which Buildbot needs
to distinguish documentation-only changes from source changes. Retrieve them
from the GitHub commit API before forwarding the payload.
"""

import hashlib
import hmac
import json
import os
import urllib.error
import urllib.request


def commit_details(repo, sha, token):
    """Fetch complete per-commit file information (paginated up to GitHub's limit)."""
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    files = []
    detail = None
    page = 1

    while True:
        url = f"{base}/repos/{repo}/commits/{sha}?per_page=100&page={page}"
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "plask-buildbot-notifier",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)

        if detail is None:
            detail = result
        batch = result.get("files", [])
        files.extend(batch)
        if len(batch) < 100:
            break
        if page >= 3:
            raise RuntimeError("GitHub commit API's 300-file limit was reached")
        page += 1

    return detail, files


def enrich_commit(commit, repo, token):
    """Supply the GitHub hook's expected fields and actual changed paths."""
    sha = commit.get("id") or commit.get("sha")
    if not sha:
        raise ValueError("Push event contains a commit without an ID")

    details, changed = commit_details(repo, sha, token)
    added, modified, removed = [], [], []
    for item in changed:
        name = item["filename"]
        status = item["status"]
        if status == "added":
            added.append(name)
        elif status == "removed":
            removed.append(name)
        else:
            modified.append(name)
            if status == "renamed" and item.get("previous_filename"):
                removed.append(item["previous_filename"])

    info = details["commit"]
    result = dict(commit)
    result.update(
        id=sha,
        url=details["html_url"],
        message=info["message"],
        timestamp=info["committer"]["date"],
        author=info["author"],
        committer=info["committer"],
        added=added,
        modified=modified,
        removed=removed,
    )
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def main():
    secret = os.environ.get("BUILDBOT_WEBHOOK_SECRET")
    if not secret:
        raise SystemExit("Configure the BUILDBOT_WEBHOOK_SECRET GitHub Actions secret")
    token = os.environ["GH_API_TOKEN"]
    url = os.environ["BUILDBOT_HOOK_URL"]
    repo = os.environ["GITHUB_REPOSITORY"]

    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as event_file:
        payload = json.load(event_file)

    if payload.get("deleted"):
        print("Deleted ref: no Buildbot change to send")
        return

    head = payload.get("head_commit")
    commits = payload.get("commits") or []
    if payload.get("created") and head:
        commits = [head]
    elif not commits:
        commits = [head] if head else [{"id": payload["after"]}]

    enriched = [enrich_commit(commit, repo, token) for commit in commits]
    payload["commits"] = enriched

    # Buildbot uses head_commit for skip-CI detection and for newly created refs.
    head_id = head.get("id") if head else payload.get("after")
    head_commit = next((commit for commit in enriched if commit["id"] == head_id), None)
    if head_commit is None:
        head_commit = enrich_commit(head or {"id": payload["after"]}, repo, token)
    payload["head_commit"] = head_commit

    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    signature = hmac.new(secret.encode("utf-8"), body, hashlib.sha1).hexdigest()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "push",
            "X-Hub-Signature": f"sha1={signature}",
            "User-Agent": "plask-buildbot-notifier",
        },
        method="POST",
    )
    # A login-page redirect must not be mistaken for a successful notification.
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=30) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"Buildbot returned HTTP {response.status}")
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Buildbot notification failed (HTTP {error.code})") from error

    print(f"Notified Buildbot of {len(enriched)} commit(s) on {payload['ref']}")


if __name__ == "__main__":
    main()
