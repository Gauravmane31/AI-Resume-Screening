from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_quick_actions_and_sidebar_navigation() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()

    assert not app.exception
    assert app.radio(key="workspace").value == "Dashboard"

    app.button(key="quick_screen").click().run()
    assert not app.exception
    assert app.radio(key="workspace").value == "Resume Screening"
    assert [title.value for title in app.title] == ["Resume screening"]

    app.radio(key="workspace").set_value("Dashboard").run()
    app.button(key="quick_eval").click().run()
    assert not app.exception
    assert app.radio(key="workspace").value == "Evaluation & Analytics"
    assert [title.value for title in app.title] == ["Evaluation & analytics"]

    for page in (
        "Dashboard",
        "Resume Screening",
        "Candidate Comparison",
        "Evaluation & Analytics",
        "About",
    ):
        app.radio(key="workspace").set_value(page).run()
        assert not app.exception
        assert app.radio(key="workspace").value == page
