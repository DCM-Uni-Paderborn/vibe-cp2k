"""QVF validation through the public validator, including linked extensions."""


def validate_archive(path):
    from qvf.validate import run

    report = run(path)
    if not report["ok"]:
        errors = [item["code"] for item in report["findings"] if item["severity"] == "error"]
        raise ValueError("QVF validation failed: " + ", ".join(errors))
    return report["findings"]
