"""Install the pinned Windows x64 PostgreSQL runtime privately, without a service."""
import base64
import hashlib
import io
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".runtime" / "postgres17"
URL = "https://registry.npmjs.org/@embedded-postgres/windows-x64/-/windows-x64-17.12.0-beta.19.tgz"
HASH = "BAbR0nRsyJZs/4wO7b5fyF3HsrhTevEo74zUr5nmFS+zX1s7MbrIOVSos0fGQoLNmpP1Ljj+Jik0B3JDz6xx9w=="


def install(archive=None):
    if (DEST / "bin" / "postgres.exe").is_file():
        return
    if archive:
        data = Path(archive).read_bytes()
    else:
        print("Installing private PostgreSQL runtime ...")
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    if hashlib.sha512(data).digest() != base64.b64decode(HASH):
        raise RuntimeError("PostgreSQL package integrity check failed.")
    DEST.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp, tarfile.open(fileobj=io.BytesIO(data)) as tar:
        path = Path(tmp) / "postgres17"
        path.mkdir()
        for entry in tar:
            if not entry.isfile():
                continue
            if entry.name.startswith("package/native/"):
                target = (path / entry.name[len("package/native/"):]).resolve()
            elif entry.name == "package/LICENSE.md":
                target = path / "LICENSE.md"
            else:
                continue
            if not target.is_relative_to(path.resolve()):
                raise RuntimeError("Unexpected archive path.")
            target.parent.mkdir(exist_ok=True, parents=True)
            with tar.extractfile(entry) as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        for name in ("postgres", "initdb", "pg_ctl"):
            if not (path / "bin" / (name + ".exe")).is_file():
                raise RuntimeError("Missing database tool " + name)
        path.rename(DEST)


if __name__ == "__main__":
    install(*sys.argv[1:])
