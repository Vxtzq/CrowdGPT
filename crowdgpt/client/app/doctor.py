"""`--doctor`: print the diagnostics report and set the exit code."""

import json

from crowdgpt.client.app import doctor_report


def _doctor_render_text(report):
    lines = ["CrowdGPT doctor", ""]
    category = None
    for check in report["checks"]:
        if check["category"] != category:
            category = check["category"]
            if len(lines) > 2:
                lines.append("")
            lines.append(f"{category}:")
        lines.append(f"  [{check['status']}] {check['name']}: {check['detail']}")
    summary = report["summary"]
    lines.extend(
        [
            "",
            f"Summary: {summary['ok']} ok, {summary['warn']} warning(s), {summary['fail']} failure(s), {summary['info']} info",
        ]
    )
    lines.append(
        "No blocking problems found."
        if summary["fail"] == 0
        else "Doctor found blocking problems. See [fail] entries above."
    )
    return "\n".join(lines)


def run_doctor(args):
    report = doctor_report._doctor_collect_report(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_doctor_render_text(report))
    return 0 if report["summary"]["fail"] == 0 else 1
