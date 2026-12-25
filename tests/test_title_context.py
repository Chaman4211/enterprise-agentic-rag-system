from src.chunking import (
    extract_paper_title,
    prepare_embedding_text,
    resolve_paper_title,
)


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


def test_extract_title_from_plain_text_arxiv_headers():
    cases = [
        (
            """Gauss–Berezin integral operators,
spinors over orthosymplectic supergroups,
and Lagrangian super-Grassmannians

Yuri A. Neretin111Supported by research funding""",
            "Gauss–Berezin integral operators, spinors over orthosymplectic supergroups, and Lagrangian super-Grassmannians",
        ),
        (
            """DAMTP-2007-77

Epsilon Expansion for Multicritical Fixed Points
and Exact Renormalisation Group Equations

J. O’Dwyer111 and H. Osborn222""",
            "Epsilon Expansion for Multicritical Fixed Points and Exact Renormalisation Group Equations",
        ),
        (
            """On harmonic quasiconformal quasi-isometries

M. Mateljević and M. Vuorinen

FILE: main.tex, printed on:""",
            "On harmonic quasiconformal quasi-isometries",
        ),
        (
            """Balanced Metrics and Noncommutative Kähler Geometry

Balanced Metrics
and Noncommutative Kähler Geometry\\star\\star
Sergio LUKIĆ""",
            "Balanced Metrics and Noncommutative Kähler Geometry",
        ),
        (
            """Dynamical symmetry breaking of lambda and vee-type three-level systems on
quantization of the field modes
Mihir Ranjan Nath111 and Surajit Sen222
###### Abstract""",
            "Dynamical symmetry breaking of lambda and vee-type three-level systems on quantization of the field modes",
        ),
        (
            """On the local time of the asymmetric Bernoulli walk

Dedicated to Professor Sándor Csörgő on his sixtieth birthday""",
            "On the local time of the asymmetric Bernoulli walk",
        ),
        (
            """TRANSIENT NEAREST NEIGHBOR RANDOM WALK
AND BESSEL PROCESS

Endre Csáki111Research supported by a grant""",
            "TRANSIENT NEAREST NEIGHBOR RANDOM WALK AND BESSEL PROCESS",
        ),
        (
            """Could dark matter or neutrinos discriminate between the enantiomers of a
chiral molecule?
Pedro Bargueño
Instituto de Matemáticas y Física Fundamental, CSIC""",
            "Could dark matter or neutrinos discriminate between the enantiomers of a chiral molecule?",
        ),
        (
            """Towards A Realistic Grand Gauge-Higgs Unification Scenario111 Talk given at
International Workshop on Physics
Nobuhito Maru""",
            "Towards A Realistic Grand Gauge-Higgs Unification Scenario",
        ),
        (
            """Development of bakelite based Resistive Plate Chambers

S. Biswasa, S. Bhattacharyab, S. Boseb
Abstract""",
            "Development of bakelite based Resistive Plate Chambers",
        ),
        (
            """OU-HET 599 February 2008

Fiber Bundles and Matrix Models
Takaaki Ishii*** e-mail address""",
            "Fiber Bundles and Matrix Models",
        ),
    ]

    for raw_text, expected in cases:
        assert extract_paper_title(raw_text) == expected


def test_plain_text_math_title_with_and_is_not_misidentified_as_author():
    text = """New constraints on $H_{0}$ and $\\Omega_{m}$ from SZE/X-RAY data and Baryon
Acoustic Oscillations

R. F. L. HOLANDA111holanda@astro.iag.usp.br, J. V. CUNHA222cunhajv@astro.iag.usp.br"""

    assert (
        extract_paper_title(text)
        == "New constraints on $H_{0}$ and $\\Omega_{m}$ from "
        "SZE/X-RAY data and Baryon Acoustic Oscillations"
    )


def test_plain_text_introduction_without_title_is_not_extracted():
    text = "\n\n§ INTRODUCTION\nOne of the most fascinating puzzles"
    assert extract_paper_title(text) is None


def test_plain_text_title_preserves_legitimate_111():
    assert (
        extract_paper_title("111 Years of Scientific Discovery\n\nAuthor Name")
        == "111 Years of Scientific Discovery"
    )


def test_resolve_title_preserves_existing_corpus_title():
    existing = "A reliable title from the processed corpus"
    extracted_text = "# A different title\\nAuthor Name\\n"

    assert resolve_paper_title(extracted_text, existing) == existing
    assert resolve_paper_title(extracted_text, "  Existing Title  ") == "Existing Title"


def test_resolve_title_extracts_when_existing_title_is_missing():
    text = "# Extracted Research Title\nAuthor Name\n"

    assert resolve_paper_title(text, None) == "Extracted Research Title"


def test_resolve_title_extracts_when_existing_title_is_blank():
    text = "# Extracted Research Title\nAuthor Name\n"

    assert resolve_paper_title(text, "   ") == "Extracted Research Title"


def test_extract_numbered_markdown_title():
    from src.chunking import extract_paper_title

    text = """## 0.1 The Enigma of the Mass.

We investigate the problem in this paper.
"""
    assert extract_paper_title(text) == "The Enigma of the Mass."


def test_extract_deeply_numbered_markdown_title():
    from src.chunking import extract_paper_title

    text = """## 0.0.1 Fundamentals and Applications of Isotope Effect in Modern Technology.

This paper discusses isotope effects.
"""
    assert (
        extract_paper_title(text)
        == "Fundamentals and Applications of Isotope Effect in Modern Technology."
    )


def test_numbered_section_heading_is_not_used_as_title():
    from src.chunking import extract_paper_title

    text = """## 1 Isotope dependence of band-gap energy.

## 1.1 Experimental results

The paper begins here.
"""
    assert extract_paper_title(text) is None


def test_report_identifier_formats_are_recognized():
    from src.chunking import _looks_like_report_identifier

    identifiers = (
        "KU-TP 041",
        "IPPP/11/35",
        "DESY 11-191",
        "TTP12-042",
        "DPF2013-148",
        "UT–13–34",
        "2011-204",
        "21-11-2010",
    )

    assert all(_looks_like_report_identifier(value) for value in identifiers)


def test_arxiv_identifier_is_recognized():
    from src.chunking import _looks_like_report_identifier

    assert _looks_like_report_identifier("0804.1156 [hep-th]")


def test_clear_title_noise_is_rejected():
    from src.chunking import _is_valid_title

    invalid_titles = (
        "∎",
        "—",
        "1",
        "0pt",
        "figuret",
        "21-11-2010",
    )

    assert all(not _is_valid_title(value) for value in invalid_titles)


def test_legitimate_scientific_title_is_preserved():
    from src.chunking import _is_valid_title

    titles = (
        "A de Bruijn - Erdős theorem and metric spaces",
        "The Lumer-Phillips Theorem For Two–parameter C0-semigroups",
        "Singular Bott-Chern Classes and the Arithmetic Grothendieck "
        "Riemann Roch Theorem for Closed Immersions",
    )

    assert all(_is_valid_title(value) for value in titles)


def test_report_identifier_before_plain_text_title():
    from src.chunking import extract_paper_title

    text = """KU-TP 041
Epsilon Expansion for Multicritical Fixed Points

Abstract
We study multicritical fixed points.
"""
    assert extract_paper_title(text) == (
        "Epsilon Expansion for Multicritical Fixed Points"
    )
