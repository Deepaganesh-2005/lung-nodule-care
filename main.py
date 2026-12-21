"""Compatibility entry point for local startup."""
if __name__ == "__main__":
    from run import main
    main()
else:
    from app.main import app
