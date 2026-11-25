"""Report generation (Task 11): the script writes the LaTeX tables and figures the hand-written text includes."""
import re

from lyskamm_s import report


def test_generated_tables_exist():
    report.main()
    assert (report.GEN / "margins.tex").exists()
    assert (report.FIG / "loads_LC2.pdf").exists()


def test_every_included_file_is_generated():
    """Every \\input{generated/...} and \\includegraphics{figures/...} of the hand-written text exists."""
    report.main()
    tex = (report.ROOT / "structural_pass1.tex").read_text()
    for name in re.findall(r"\\input\{generated/([^}]+)\}", tex):
        assert (report.GEN / (name if name.endswith(".tex") else name + ".tex")).exists(), name
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", tex):
        assert (report.FIG / name).exists() or (report.FIG / (name + ".pdf")).exists(), name


def test_tex_escape():
    assert report.tex("a_b & 5 % #") == r"a\_b \& 5 \% \#"


def test_ms_cell_near_zero():
    from lyskamm_s import report as Rp
    s = Rp.ms_cell(-0.002)
    assert "fail" not in s and "0.00" in s and "$-$" not in s      # no red "−0.00" (review C8.5)
    assert "fail" in Rp.ms_cell(-0.01)


def test_qty_small_pressure_in_kpa():
    from lyskamm_s import report as Rp
    assert Rp.qty(4007.0, "Pa") == "4.0 kPa"                     # motor-tube row was "0.00 MPa" (review C6.11)
