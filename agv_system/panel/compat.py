def unlink_optional(path):
    """Path.unlink(missing_ok=True) for Python 3.6."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
