"""Offline backup of the bundled PostgreSQL instance and private scans."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def backup():
    from app.local_db import DATA, INSTANCE, PRIVATE, control

    def check_stopped():
        if os.environ.get("DATABASE_URL"):
            raise SystemExit("Only the bundled PostgreSQL database is supported.")
        if not (DATA / "PG_VERSION").is_file():
            raise SystemExit("The bundled PostgreSQL instance has not been initialized.")
        if (DATA / "postmaster.pid").exists() or list(PRIVATE.glob("portal-*.running")) or control("status", check=False) != 3:
            raise SystemExit("Use Stop Portal.cmd before backing up. Keep the portal closed until backup completes.")

    check_stopped()
    folder = PRIVATE / "backups"
    folder.mkdir(exist_ok=True)
    name = datetime.now(timezone.utc).strftime("lung-care-%Y%m%d-%H%M%S-%f")
    temp = folder / (name + ".partial")
    with zipfile.ZipFile(temp,"x",zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        for key in ("owner.key","app.key"):
            out.write(PRIVATE/key, "local/"+key)
        for root in (DATA, INSTANCE / "private_storage" / "scans"):
            for path in [root, *root.rglob("*")]:
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError("Linked storage is not supported.")
                if path.exists():
                    out.write(path,path.relative_to(INSTANCE).as_posix())
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Backup could not be verified.")
    check_stopped()
    finished = temp.with_suffix(".zip")
    temp.rename(finished)
    return finished


def restore(archive_path, destination):
    destination=Path(destination).resolve()
    if destination.exists():
        raise SystemExit("Choose a new directory. Existing files will never be overwritten.")
    os.environ["LUNG_INSTANCE"]=str(destination)
    from app.local_db import private_dir
    with zipfile.ZipFile(archive_path) as archive:
        names=set(archive.namelist())
        if not {"local/owner.key","local/app.key","local/pgdata/PG_VERSION"}.issubset(names) or archive.testzip():
            raise ValueError("Invalid archive")
        if archive.read("local/pgdata/PG_VERSION").strip()!=b"17":
            raise ValueError("Requires a PostgreSQL 17 archive")
        for name in names:
            if not (name.startswith(("local/pgdata/","private_storage/scans/")) or name in {"local/owner.key","local/app.key"}):
                raise ValueError("Unexpected backup file")
            if ".." in name or "\\" in name or ":" in name or not (destination/name).resolve().is_relative_to(destination):
                raise ValueError("Invalid backup path")
        private_dir()
        archive.extractall(destination)
    print("Restored to",destination)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--restore",nargs=2,metavar=("ARCHIVE","NEW_INSTANCE_DIRECTORY"))
    args=parser.parse_args()
    if args.restore:
        restore(*args.restore)
    else:
        print("Verified offline backup",backup())
