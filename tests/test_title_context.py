from src.chunking import extract_paper_title, prepare_embedding_text


def test_extract_title_with_author_separator():
    text = "# Example Research Paper111Jane Smith\nAbstract text."
    assert extract_paper_title(text) == "Example Research Paper"


def test_extract_title_after_front_matter():
    text = (
        "††thanks: Supported by a research grant.\n"
        "Some publication metadata.\n"
        "# Consistent Interactions of Yang-Mills Theory: A Review\n"
        "Ashkbiz Danehkar  danehkar@example.com\n"
    )
    assert extract_paper_title(text) == (
        "Consistent Interactions of Yang-Mills Theory: A Review"
    )


def test_extract_multiline_markdown_heading():
    text = (
        "# Symmetry breaking and quantum correlations\n"
        "# in finite systems: Studies of quantum dots\n"
        "Constantine Yannouleas and Uzi Landman\n"
    )
    assert extract_paper_title(text) == (
        "Symmetry breaking and quantum correlations "
        "in finite systems: Studies of quantum dots"
    )


def test_extract_title_from_lone_heading_marker():
    text = "#\nCan the tidal quality factors of terrestrial planets scale?\n"
    assert extract_paper_title(text) == (
        "Can the tidal quality factors of terrestrial planets scale?"
    )


def test_skip_front_matter_before_title_heading():
    text = (
        r"11\institutetext: Department of Mathematics" + "\n"
        "Some affiliation details\n"
        "# Efficient Divide-and-Conquer Implementations Of Symmetric FSAs\n"
        "David Pritchard\n"
    )
    assert extract_paper_title(text) == (
        "Efficient Divide-and-Conquer Implementations Of Symmetric FSAs"
    )


def test_extract_title_with_unmarked_lowercase_continuation():
    text = chr(10).join(
        [
            "Rep. Prog. Phys. 70 (2007) 2067-2148",
            "# Symmetry breaking and quantum correlations in finite systems: Studies of",
            "quantum dots and ultracold Bose gases and related nuclear and chemical methods",
            "Constantine Yannouleas and Uzi Landman",
        ]
    )
    assert extract_paper_title(text) == (
        "Symmetry breaking and quantum correlations in finite systems: Studies of "
        "quantum dots and ultracold Bose gases and related nuclear and chemical methods"
    )


def test_extract_title_with_lowercase_continuation_and_author_boundary():
    text = chr(10).join(
        [
            "# Can the tidal quality factors of terrestrial planets and moons scale as",
            "positive powers of the tidal frequency?",
            "Michael Efroimsky",
            "Abstract text.",
        ]
    )
    assert extract_paper_title(text) == (
        "Can the tidal quality factors of terrestrial planets and moons scale as "
        "positive powers of the tidal frequency?"
    )


def test_unmarked_title_is_left_unset():
    text = (
        "On harmonic quasiconformal quasi-isometries\n"
        "M. Mateljević and M. Vuorinen\n"
        "Abstract. The purpose of this paper is to explore conditions.\n"
    )
    assert extract_paper_title(text) is None


def test_ambiguous_or_invalid_heading_is_left_unset():
    assert extract_paper_title("#") is None
    assert extract_paper_title("# Abstract") is None
    assert extract_paper_title("# " + "A" * 301) is None
    assert extract_paper_title("# author@example.com") is None


def test_extract_title_from_empty_text():
    assert extract_paper_title("") is None
    assert extract_paper_title("   ") is None
    assert extract_paper_title(None) is None


def test_prepare_embedding_text_adds_title():
    original = r"Equation: $E = mc^2$"
    result = prepare_embedding_text(original, "Physics Research")
    assert result == f"Title: Physics Research | {original}"
    assert original in result


def test_prepare_embedding_text_without_title_is_unchanged():
    original = "Original chunk text"
    assert prepare_embedding_text(original) == original
    assert prepare_embedding_text(original, "  ") == original


def test_extended_abstract_is_valid_part_of_title():
    text = (
        "# Simple, Linear-time Modular Decomposition(Extended Abstract)111Marc Tedder"
    )
    assert extract_paper_title(text) == (
        "Simple, Linear-time Modular Decomposition(Extended Abstract)"
    )


def test_introduction_phrase_is_valid_part_of_title():
    text = "# Introduction to scattering theory"
    assert extract_paper_title(text) == "Introduction to scattering theory"


def test_title_footnote_is_removed():
    text = chr(10).join(
        [
            "# Gradient flow approach to geometric convergence analysis of preconditioned",
            "eigensolvers ††thanks: Received by the editors June 16, 2008; revised March 5,",
            "2009; accepted March 16, 2009.",
            "Andrew V. Knyazev",
        ]
    )
    assert extract_paper_title(text) == (
        "Gradient flow approach to geometric convergence analysis of preconditioned "
        "eigensolvers"
    )


def test_latex_thanks_footnote_is_removed():
    text = "# A useful title" + chr(92) + "thanks{Funding information}"
    assert extract_paper_title(text) == "A useful title"


def test_standalone_abstract_heading_is_rejected():
    assert extract_paper_title("# Abstract") is None


def test_extract_title_with_at_symbol_not_email():
    text = (
        "# The exchange coupling between the valence electrons of the fullerene cage\n"
        "and the electrons of the N atoms in N@C${}_{60}^{-1,3}$\n"
        "L. Udvardi  Budapest University of Technology and Economics"
    )
    assert extract_paper_title(text) == (
        "The exchange coupling between the valence electrons of the fullerene cage "
        "and the electrons of the N atoms in N@C${}_{60}^{-1,3}$"
    )


def test_author_email_is_not_appended_to_title():
    text = (
        "# Calculating Ellipse Overlap Areas\n"
        "gbhughes@calpoly.edu m.chraibi@fz-juelich.de\n"
        "###### Abstract"
    )
    assert extract_paper_title(text) == "Calculating Ellipse Overlap Areas"


def test_at_symbol_in_lhc_title_is_valid():
    text = (
        "-titleHadron Collider Physics Symposium 2011 11institutetext: Nikhef\n"
        "# QCD studies in the forward region @ LHCb\n"
        "Victor Coco victor.coco@cern.ch on behalf of LHCb collaboration"
    )
    assert extract_paper_title(text) == ("QCD studies in the forward region @ LHCb")


def test_lowercase_author_line_before_email_is_not_appended():
    text = (
        "# contact structure on 2-step nilpotent lie groups\n"
        "babak hasanzadeye seyedi young researchers and elit club islamic azad\n"
        "university tabriz branch, iran babakmath777@gmail.com\n"
        "###### Abstract."
    )
    assert extract_paper_title(text) == (
        "contact structure on 2-step nilpotent lie groups"
    )


def test_extract_title_with_uppercase_continuation_and_inline_footnote():
    text = (
        "# General-Purpose Computing  \n"
        "on a  \n"
        "Semantic Network Substrate111Rodriguez, M.A."
    )
    assert extract_paper_title(text) == (
        "General-Purpose Computing on a Semantic Network Substrate"
    )


def test_extract_title_with_uppercase_continuation_after_article():
    text = (
        "# Angles Between Infinite Dimensional Subspaces with Applications to the\n"
        "Rayleigh-Ritz and Alternating Projectors Methods111"
        "A preliminary version is available"
    )
    assert extract_paper_title(text) == (
        "Angles Between Infinite Dimensional Subspaces with Applications to the "
        "Rayleigh-Ritz and Alternating Projectors Methods"
    )


def test_extract_title_with_short_uppercase_continuation():
    text = (
        "# On Cuspidal Representations of General Linear Groups over Discrete Valuation\n"
        "Rings\n"
        "Anne-Marie Aubert  C.N.R.S., Institut de Mathématiques de Jussieu"
    )
    assert extract_paper_title(text) == (
        "On Cuspidal Representations of General Linear Groups over Discrete Valuation Rings"
    )


def test_extract_title_stops_before_author_lines():
    cases = [
        (
            [
                "# Third Order Newton’s Method for Zernike Polynomial Zeros",
                "Richard J. Mathar http://www.strw.leidenuniv.nl/ mathar",
                "mathar@strw.leidenuniv.nl Leiden Observatory",
            ],
            "Third Order Newton’s Method for Zernike Polynomial Zeros",
        ),
        (
            [
                "# On the Hopf Algebra of Rooted Trees",
                "Shouchuan Zhang, Jieqiong He, Peng Wang",
                "Department of Mathematics, Hunan University",
            ],
            "On the Hopf Algebra of Rooted Trees",
        ),
        (
            [
                "# Mod $2$ cohomology of $2$-local finite groups of low rank",
                "Shizuo Kaji  Department of Mathematics Kyoto University Kyoto 606-8502",
                "Japan  kaji@math.kyoto-u.ac.jp",
            ],
            "Mod $2$ cohomology of $2$-local finite groups of low rank",
        ),
        (
            [
                "# A Polynomial Time Algorithm for Graph Isomorphism",
                "Reiner Czerwinski",
                "Institut für Softwaretechnik",
            ],
            "A Polynomial Time Algorithm for Graph Isomorphism",
        ),
        (
            [
                "# Can the tidal quality factors of terrestrial planets and moons scale as",
                "positive powers of the tidal frequency?",
                "Michael Efroimsky",
                "US Naval Observatory, Washington DC",
            ],
            "Can the tidal quality factors of terrestrial planets and moons scale as positive powers of the tidal frequency?",
        ),
        (
            [
                "# Test of a modified BCS theory performance in the Picket Fence Model",
                "V.Yu. Ponomarev  and A.I. Vdovin  Institut für Kernphysik, Technische",
                "Universität Darmstadt",
            ],
            "Test of a modified BCS theory performance in the Picket Fence Model",
        ),
    ]

    for lines, expected in cases:
        assert extract_paper_title("\n".join(lines)) == expected


def test_extract_title_handles_author_footnotes_and_title_thanks():
    cases = [
        (
            """# Generalized D-Forms Have No Spurious Creases
Erik D. Demaine111Partially supported by NSF CAREER award""",
            "Generalized D-Forms Have No Spurious Creases",
        ),
        (
            """# A codimension two CR singular submanifold that is formally equivalent to a
symmetric quadric
Xiaojun Huang111 Supported in part by NSF-0500626""",
            (
                "A codimension two CR singular submanifold that is formally equivalent "
                "to a symmetric quadric"
            ),
        ),
        (
            """# Faster Lossy Generalized Flow via
Interior Point Algorithms††thanks: This material is based upon work supported""",
            "Faster Lossy Generalized Flow via Interior Point Algorithms",
        ),
    ]

    for raw_text, expected in cases:
        assert extract_paper_title(raw_text) == expected


def test_numeric_111_at_start_of_title_is_preserved():
    assert (
        extract_paper_title("# 111 Years of Scientific Discovery")
        == "111 Years of Scientific Discovery"
    )


def test_111th_inside_title_is_preserved():
    assert (
        extract_paper_title("# The 111th Meridian: A Mathematical Study")
        == "The 111th Meridian: A Mathematical Study"
    )


def test_title_ending_in_111_is_preserved():
    assert extract_paper_title("# A Study of 111") == "A Study of 111"
