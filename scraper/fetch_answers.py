"""Scrape all answers for a Zhihu question using Playwright.

Strategy: load the page with auth cookies, then use the browser's fetch()
to call Zhihu's v4 API directly — this avoids x-zse-96 signature issues
since the browser context has all auth state.
"""

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from playwright.async_api import async_playwright

from scraper.cookies import load_cookies

DATA_DIR = Path(__file__).parent.parent / "data"

# Fields to request from the API
INCLUDE_FIELDS = (
    "data[*].content,voteup_count,comment_count,"
    "created_time,updated_time,"
    "author.name,author.url_token,author.headline,author.avatar_url,"
    "is_collapsed,collapse_reason,"
    "suggest_edit,mark_infos,excerpt"
)


def extract_question_id(url: str) -> str:
    """Extract numeric question ID from a Zhihu URL."""
    m = re.search(r"question/(\d+)", url)
    if not m:
        raise ValueError(f"Cannot extract question ID from URL: {url}")
    return m.group(1)


def _clean_comment(raw: dict) -> dict:
    """Extract useful fields from a raw comment API object."""
    author = raw.get("author", {}).get("member", {})
    comment = {
        "id": raw.get("id"),
        "author_name": author.get("name", ""),
        "content": raw.get("content", ""),
        "like_count": raw.get("like_count", 0),
        "created_time": raw.get("created_time"),
    }
    # Reply-to info
    reply_to_author = raw.get("reply_to_author")
    if reply_to_author:
        reply_to = reply_to_author.get("member", {})
        if reply_to and reply_to.get("name"):
            comment["reply_to"] = reply_to["name"]
    return comment


def _clean_comments(raw_comments: list[dict]) -> list[dict]:
    """Clean root comments and their child replies."""
    cleaned = []
    for rc in raw_comments:
        root = _clean_comment(rc)
        # Child comments (replies to this root comment)
        raw_children = rc.get("child_comments", [])
        if isinstance(raw_children, dict):
            child_comments = raw_children.get("data", [])
        elif isinstance(raw_children, list):
            child_comments = raw_children
        else:
            child_comments = []
        if child_comments:
            root["replies"] = [_clean_comment(c) for c in child_comments]
        cleaned.append(root)
    return cleaned


async def fetch_question_answers(url: str, output_path: str | Path | None = None) -> dict:
    """Fetch all answers for a Zhihu question via the v4 API."""
    question_id = extract_question_id(url)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 800},
        )

        await load_cookies(context)
        page = await context.new_page()

        # Load the question page first to establish session state
        print(f"loading question page: {url}")
        await page.goto(url, wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(2000)

        # Get question metadata from the page
        question_title = ""
        question_detail = ""
        title_el = page.locator("h1.QuestionHeader-title")
        if await title_el.count() > 0:
            question_title = await title_el.first.inner_text()
        detail_el = page.locator("div.QuestionRichText")
        if await detail_el.count() > 0:
            question_detail = await detail_el.first.inner_text()

        # Use browser fetch to paginate through the v4 API
        all_answers = []
        offset = 0
        limit = 20
        total = None

        print("fetching answers via v4 API...")
        while True:
            api_url = (
                f"https://www.zhihu.com/api/v4/questions/{question_id}/answers"
                f"?include={INCLUDE_FIELDS}"
                f"&limit={limit}&offset={offset}"
                f"&sort_by=default&platform=desktop"
            )

            page_result = await page.evaluate("""async (url) => {
                try {
                    const resp = await fetch(url, {credentials: 'include'});
                    if (!resp.ok) {
                        return {error: resp.status, text: await resp.text()};
                    }
                    return await resp.json();
                } catch(e) {
                    return {error: e.message};
                }
            }""", api_url)

            if "error" in page_result:
                print(f"  API error at offset {offset}: {page_result}")
                break

            # Zhihu's v4 API can return HTTP 200 with an error object in the body
            # (e.g. auth expired / rate limited); detect and bail out instead of
            # silently treating it as an empty result set.
            if isinstance(page_result.get("error"), dict):
                print(f"  API error payload at offset {offset}: {page_result['error']}")
                break

            data = page_result.get("data", [])
            paging = page_result.get("paging", {})

            if total is None:
                total = paging.get("totals")
                print(f"  total answers reported: {total if total is not None else '?'}")

            all_answers.extend(data)
            print(f"  fetched {len(data)} answers (offset={offset}, total so far: {len(all_answers)})")

            if paging.get("is_end", False) or not data:
                break

            offset += limit
            # Small delay to avoid rate limiting
            await page.wait_for_timeout(500)

        # Load cached answer IDs to skip comment fetching for existing answers
        cached_answer_ids = set()
        if output_path is None:
            cache_path = DATA_DIR / f"question_{question_id}.json"
        else:
            cache_path = Path(output_path)
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_answer_ids = {
                a["id"] for a in cached.get("answers", [])
                if a.get("comments") is not None
            }
            if cached_answer_ids:
                print(f"  {len(cached_answer_ids)} answers already cached, skipping their comments")

        # Fetch comments for each answer
        print("fetching comments for each answer...")
        for i, ans in enumerate(all_answers):
            answer_id = ans.get("id")
            comment_count = ans.get("comment_count", 0)
            if not answer_id or comment_count == 0:
                ans["_comments"] = []
                continue

            if answer_id in cached_answer_ids:
                # Reuse cached comments for this answer
                cached_ans = next(
                    (a for a in cached.get("answers", []) if a["id"] == answer_id),
                    None,
                )
                ans["_comments_cleaned"] = cached_ans["comments"] if cached_ans else []
                continue

            comments = []
            comment_offset = 0
            comment_limit = 20
            while True:
                comment_url = (
                    f"https://www.zhihu.com/api/v4/answers/{answer_id}"
                    f"/root_comments?order=normal&limit={comment_limit}"
                    f"&offset={comment_offset}&status=open"
                )
                comment_result = await page.evaluate("""async (url) => {
                    try {
                        const resp = await fetch(url, {credentials: 'include'});
                        if (!resp.ok) return {error: resp.status};
                        return await resp.json();
                    } catch(e) {
                        return {error: e.message};
                    }
                }""", comment_url)

                if "error" in comment_result:
                    break
                if isinstance(comment_result.get("error"), dict):
                    break

                c_data = comment_result.get("data", [])
                comments.extend(c_data)
                c_paging = comment_result.get("paging", {})
                if c_paging.get("is_end", True) or not c_data:
                    break
                comment_offset += comment_limit
                await page.wait_for_timeout(300)

            ans["_comments"] = comments
            print(
                f"  [{i + 1}/{len(all_answers)}] answer {answer_id}: "
                f"{len(comments)} comments fetched"
            )
            await page.wait_for_timeout(300)

        await browser.close()

    # Clean up answer data — extract useful fields
    cleaned_answers = []
    for ans in all_answers:
        author = ans.get("author", {})
        cleaned = {
            "id": ans.get("id"),
            "author_name": author.get("name", ""),
            "author_url_token": author.get("url_token", ""),
            "author_headline": author.get("headline", ""),
            "voteup_count": ans.get("voteup_count", 0),
            "comment_count": ans.get("comment_count", 0),
            "content": ans.get("content", ""),
            "excerpt": ans.get("excerpt", ""),
            "created_time": ans.get("created_time"),
            "updated_time": ans.get("updated_time"),
            "is_collapsed": ans.get("is_collapsed", False),
            "comments": ans.get("_comments_cleaned")
                if "_comments_cleaned" in ans
                else _clean_comments(ans.get("_comments", [])),
        }
        cleaned_answers.append(cleaned)

    result = {
        "question_id": question_id,
        "url": url,
        "question_title": question_title,
        "question_detail": question_detail,
        "answer_count": len(cleaned_answers),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "answers": cleaned_answers,
    }

    # Save to file
    if output_path is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DATA_DIR / f"question_{question_id}.json"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"saved {len(cleaned_answers)} answers to {output_path}")
    return result


async def main():
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else (
        "https://www.zhihu.com/question/2028243941196054744"
    )
    result = await fetch_question_answers(url)
    print(f"\nQuestion: {result['question_title']}")
    print(f"Answers collected: {result['answer_count']}")


if __name__ == "__main__":
    asyncio.run(main())
