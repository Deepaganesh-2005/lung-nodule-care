"""Local Windows launcher for the Lung Nodule Care portal."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from threading import Thread
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def check_ollama():
    if os.environ.get("OLLAMA_URL"):
        return
    for attempt in range(12):
        try:
            with urlopen("http://127.0.0.1:11434/api/tags", timeout=1) as r:
                if os.environ.get("OLLAMA_MODEL", "medgemma:latest").encode() not in r.read():
                    print("MedGemma is missing locally. Scan review will use the unavailable message.")
                return
        except OSError:
            if not attempt:
                exe = shutil.which("ollama")
                if not exe:
                    break
                env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434")
                subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, env=env,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            time.sleep(0.5)
    print("Ollama unavailable. Scan review will continue without generated suggestions.")


def main():
    venv = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
        raise SystemExit(subprocess.call([str(venv), str(ROOT / "run.py"), *sys.argv[1:]]))
    args = argparse.ArgumentParser()
    args.add_argument("--sqlite", action="store_true", help="Use the separate SQLite development database.")
    args.add_argument("--stop", action="store_true", help="Stop the portal on the selected local port.")
    args.add_argument("--stop-db", action="store_true", help="Stop the private PostgreSQL instance after closing the portal.")
    args.add_argument("--add-admin", action="store_true", help="Create an administrator interactively and exit.")
    args.add_argument("--port", default=5000, type=int)
    options = args.parse_args()
    from app import local_db
    signal = local_db.PRIVATE / f"portal-{options.port}.running"
    if options.stop:
        signal.unlink(missing_ok=True)
        deadline = time.monotonic() + 210
        import socket
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                probe.settimeout(0.5)
                if probe.connect_ex(("127.0.0.1", options.port)) != 0:
                    break
            time.sleep(0.4)
        else:
            raise SystemExit("The port is still in use. Check the running portal window.")
        print("Portal stopped.")
    if options.stop_db:
        if list(local_db.PRIVATE.glob("portal-*.running")):
            raise SystemExit("Stop the running portal first.")
        local_db.stop()
        print("Local PostgreSQL stopped.")
    if options.stop or options.stop_db:
        return
    if not options.add_admin and signal.exists():
        import socket
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", options.port)) == 0:
                print(f"Portal already running at http://127.0.0.1:{options.port}/")
                return
    if options.sqlite:
        os.environ.pop("DATABASE_URL", None)
    elif not os.environ.get("DATABASE_URL"):
        local_db.start()
    os.environ.setdefault("FLASK_SECRET_KEY", local_db.secret("sqlite-session.key" if options.sqlite else "session.key"))
    from app.db import SessionLocal, engine, initialize_database
    from app.models import AuditLog, User
    from sqlalchemy import select
    initialize_database()
    with SessionLocal() as db:
        if options.add_admin or not db.scalar(select(User.id).where(User.role == "admin", User.is_active.is_(True))):
            from getpass import getpass
            print("Set up a local administrator.")
            email = input("Email: ").strip().casefold()
            password = getpass("Password (12 or more characters): ")
            if not 12 <= len(password) <= 512 or password != getpass("Repeat password: ") or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email) or len(email) > 320:
                raise SystemExit("Invalid email, short password or passwords did not match.")
            if db.scalar(select(User.id).where(User.email == email)):
                raise SystemExit("That email is in use. Choose a different administrator email.")
            admin = User(name="Administrator", role="admin", email=email)
            admin.set_password(password)
            db.add(admin)
            db.flush()
            db.add(AuditLog(action="local_admin_created", target_type="user", target_id=str(admin.id)))
            db.commit()
            print("Administrator created.")
    if options.add_admin:
        return
    check_ollama()
    from app.main import app
    from waitress import create_server
    server = create_server(app, host="127.0.0.1", port=options.port, threads=6,
                           channel_timeout=300, max_request_body_size=18 * 1024 * 1024,
                           expose_tracebacks=False)
    worker = Thread(target=server.run, daemon=True)
    signal.write_text(str(os.getpid()), encoding="ascii")
    worker.start()
    print(f"Lung Nodule Care at http://127.0.0.1:{options.port}/ using {engine.dialect.name}", flush=True)
    try:
        while signal.is_file() and worker.is_alive():
            worker.join(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.unlink(missing_ok=True)
        server.task_dispatcher.shutdown(timeout=200)
        server.close()
        engine.dispose()


if __name__ == "__main__":
    main()
