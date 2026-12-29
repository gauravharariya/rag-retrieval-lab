"""Step 2: download the FastAPI tutorial + advanced user-guide docs (English markdown).

Saves them under rag_poc/data/docs/{tutorial,advanced}/...
Source: https://github.com/fastapi/fastapi (MIT licensed docs/code).
"""
import io
import pathlib
import tarfile

import requests

URL = "https://codeload.github.com/fastapi/fastapi/tar.gz/refs/heads/master"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "docs"
PREFIXES = ("docs/en/docs/tutorial/", "docs/en/docs/advanced/")


def main() -> None:
    print("Downloading FastAPI repo archive (~ tens of MB)...")
    resp = requests.get(URL, timeout=300)
    resp.raise_for_status()

    saved = 0
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            # Strip the top-level folder, e.g. "fastapi-master/"
            path = member.name.split("/", 1)[-1]
            if not (member.isfile() and path.endswith(".md") and path.startswith(PREFIXES)):
                continue
            dest = OUT / path.replace("docs/en/docs/", "")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tf.extractfile(member).read())
            saved += 1

    print(f"Saved {saved} markdown files to {OUT}")


if __name__ == "__main__":
    main()
