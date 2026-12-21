"""Windows-only local PostgreSQL lifecycle. No system service or external listener."""
import os
from pathlib import Path
import secrets
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".runtime" / "postgres17" / "bin"
INSTANCE = Path(os.environ.get("LUNG_INSTANCE", ROOT / "instance")).resolve()
PRIVATE = INSTANCE / "local"
DATA = PRIVATE / "pgdata"
PORT = int(os.environ.get("LUNG_PG_PORT", "55432"))
HOST = "127.0.0.1"


def private_dir():
    if not PRIVATE.exists():
        PRIVATE.mkdir(parents=True, mode=0o700)
        if os.name == "nt":
            identity = subprocess.check_output(["whoami"], text=True).strip()
            subprocess.run(["icacls", str(PRIVATE), "/inheritance:r", "/grant:r",
                            identity + ":(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"],
                           stdout=subprocess.DEVNULL, check=True)


def secret(name):
    private_dir()
    path = PRIVATE / name
    if not path.exists():
        with path.open("x", encoding="ascii") as f:
            f.write(secrets.token_hex(32) + "\n")
    value = path.read_text(encoding="ascii").strip()
    if len(value) != 64:
        raise RuntimeError("Invalid local credential file " + name)
    return value


def control(*args, check=True):
    return subprocess.run([str(BIN / "pg_ctl.exe"), "-D", str(DATA), *args],
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          check=check, timeout=60).returncode


def stop():
    if DATA.exists() and control("status", check=False) == 0:
        control("-w", "-m", "fast", "stop")


def start():
    import psycopg
    from psycopg import sql
    if not (BIN / "pg_ctl.exe").is_file():
        raise RuntimeError("Run python scripts/install_pg.py to install PostgreSQL.")
    if not 1024 <= PORT <= 65535:
        raise ValueError("Invalid local database port.")
    if (DATA / "PG_VERSION").exists() and not all((PRIVATE / x).exists() for x in ("owner.key", "app.key")):
        raise RuntimeError("Local PostgreSQL credentials are missing. Restore your instance backup.")
    owner = secret("owner.key")
    password = secret("app.key")
    if not (DATA / "PG_VERSION").exists():
        subprocess.run([str(BIN / "initdb.exe"), "-D", str(DATA), "-U", "portal_owner",
                        "--pwfile=" + str(PRIVATE / "owner.key"), "-A", "scram-sha-256",
                        "--encoding=UTF8", "--locale=C"], check=True, stdout=subprocess.DEVNULL)
    if control("status", check=False) != 0:
        control("-w", "-l", str(PRIVATE / "postgres.log"), "-o",
                f"-h {HOST} -p {PORT} -c timezone=UTC -c log_statement=none -c log_min_error_statement=panic", "start")
    args = dict(host=HOST, port=PORT, connect_timeout=5, user="portal_owner", password=owner,
                dbname="postgres", autocommit=True)
    with psycopg.connect(**args) as conn:
        if Path(conn.execute("SHOW data_directory").fetchone()[0]).resolve() != DATA:
            raise RuntimeError("Another database is already on the selected port.")
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='portal_app'").fetchone():
            conn.execute(sql.SQL("CREATE ROLE portal_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}")
                         .format(sql.Literal(password)))
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname='lung_care'").fetchone():
            conn.execute("CREATE DATABASE lung_care OWNER portal_app")
            conn.execute("REVOKE CONNECT ON DATABASE lung_care FROM PUBLIC")
    os.environ["DATABASE_URL"] = f"postgresql+psycopg://portal_app:{password}@{HOST}:{PORT}/lung_care"
    os.environ["LUNG_IMPORT_LOCAL"] = "1"
