"""Parse zhihu_cookies.tsv into Playwright-compatible cookie dicts."""

import csv
from pathlib import Path


def parse_cookies_tsv(tsv_path: str | Path) -> list[dict]:
    """Parse a TSV cookie file (e.g. exported from browser) into Playwright cookie format.

    Expected TSV columns (tab-separated):
      name, value, domain, path, expires, size, httpOnly, secure, sameSite, ...

    The checkmark character '✓' is treated as True for boolean fields.
    """
    cookies = []
    tsv_path = Path(tsv_path)

    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 6:
                continue

            name = row[0]
            value = row[1]
            domain = row[2]
            path = row[3]
            expires_str = row[4]
            # columns 5=size, 6=httpOnly, 7=secure, 8=sameSite
            http_only = len(row) > 6 and row[6].strip() == "✓"
            secure = len(row) > 7 and row[7].strip() == "✓"
            same_site = row[8].strip() if len(row) > 8 and row[8].strip() else "Lax"

            # Playwright expects sameSite as one of "Strict", "Lax", "None"
            if same_site not in ("Strict", "Lax", "None"):
                same_site = "Lax"

            cookie = {
                "name": name,
                "value": value,
                "domain": domain,
                "path": path,
                "httpOnly": http_only,
                "secure": secure,
                "sameSite": same_site,
            }

            # Handle expiry — "Session" means no expires
            if expires_str and expires_str != "Session":
                from datetime import datetime, timezone

                try:
                    dt = datetime.fromisoformat(expires_str.replace("Z", "+00:00"))
                    cookie["expires"] = int(dt.timestamp())
                except ValueError:
                    pass  # skip invalid dates, treat as session cookie

            cookies.append(cookie)

    return cookies


async def load_cookies(context, tsv_path: str | Path = None):
    """Load cookies from TSV file into a Playwright browser context."""
    if tsv_path is None:
        tsv_path = Path(__file__).parent.parent / "zhihu_cookies.tsv"

    cookies = parse_cookies_tsv(tsv_path)
    await context.add_cookies(cookies)
    return cookies
