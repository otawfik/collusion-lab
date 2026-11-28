"""Numbers reported by Calvano, Calzolari, Denicolo and Pastorello, with where each is stated.

Sources, all read directly:
  PAPER     "Artificial Intelligence, Algorithmic Pricing, and Collusion", American Economic
            Review 110(10), 2020, 3267-3297, doi:10.1257/aer.20190623. Read in the authors'
            accepted manuscript, https://hdl.handle.net/11585/773828; section numbers
            below are that manuscript's (3 Outcomes, 4 Anatomy of collusion), table and
            figure numbers are the same in both.
  APPENDIX  Online appendix, https://www.aeaweb.org/doi/10.1257/aer.20190623.appx
  PACKAGE   The authors' replication package (Fortran and R), openICPSR project 119462,
            doi:10.3886/E119462V1. File names below are paths inside that package.
  SLIDES    V. Denicolo, FTC hearing slides,
            https://www.ftc.gov/system/files/documents/public_events/1494697/2_vincenzo_denicolo.pdf

Nothing here is used in a computation. The values sit next to this repository's numbers
in the result files and tables so the two can be compared.
"""
from __future__ import annotations

PAPER = "Calvano et al. (2020), AER 110(10)"
APPENDIX = "Calvano et al. (2020), online appendix"
PACKAGE = "Calvano et al. (2020), replication package, openICPSR 119462"
SLIDES_URL = "https://www.ftc.gov/system/files/documents/public_events/1494697/2_vincenzo_denicolo.pdf"

# Representative experiment (alpha = 0.15, beta = 4e-6), 1,000 sessions. Table I of the paper;
# the same numbers are in AER_paper_Rscripts/table_I/table_I.txt in the package.
TABLE_I_COLUMNS = ("1, symmetric", "1, asymmetric", "1", "2", "3 or more", "all", "Nash")
TABLE_I = {
    "frequency":        (0.277, 0.366, 0.643, 0.238, 0.119, 1.000, 0.505),
    "delta_mean":       (0.866, 0.855, 0.860, 0.846, 0.793, 0.849, 0.854),
    "delta_sd":         (0.115, 0.114, 0.114, 0.104, 0.097, 0.112, 0.108),
    "eq_on_path":       (0.686, 0.661, 0.672, 0.294, 0.025, 0.505, 1.000),
    "q_loss_path_mean": (0.001, 0.001, 0.001, 0.002, 0.004, 0.002, 0.000),
    "q_loss_path_sd":   (0.002, 0.004, 0.003, 0.003, 0.006, 0.004, 0.000),
    "q_loss_all_mean":  (0.018, 0.018, 0.018, 0.018, 0.018, 0.018, 0.018),
    "q_loss_all_sd":    (0.006, 0.007, 0.006, 0.006, 0.006, 0.006, 0.006),
}
TABLE_I_SOURCE = f"{PAPER}, Table I"

BASELINE = {
    "delta": 0.849, "eq_on_path": 0.505, "q_loss_path": 0.002, "q_loss_all": 0.018,
    "unprofitable": 0.936,
    "source": f"{PAPER}, Table I; {APPENDIX}, Table A5 (row n = 2; 'IC' is the share of "
              "sessions in which the deviation is unprofitable)",
}

# Number of firms, same alpha and beta. Online appendix, Table A5.
NFIRMS = {
    2: {"delta": 0.849, "eq_on_path": 0.505, "unprofitable": 0.936},
    3: {"delta": 0.643, "eq_on_path": 0.184, "unprofitable": 0.882},
    4: {"delta": 0.559, "eq_on_path": 0.717, "unprofitable": 0.899},
}
NFIRMS_SOURCE = f"{APPENDIX}, Table A5"

# Grid of alpha and beta (100 x 100 cells, 1,000 sessions each). Section 3 of the paper.
GRID = {
    "midpoint_periods": 850_000,
    "midpoint_periods_source": f"{PAPER}, Section 3.2: 'with alpha = 0.125 and beta = 1e-5 (the "
                               "mid-point of the grid) convergence is achieved on average after "
                               "850,000 periods'. The package records the period of the last "
                               "strategy change, i.e. it leaves out the 100,000 stable periods "
                               "that end a session (LearningSimulation.f90, timeToConvergence)",
    "delta_range": (0.70, 0.90),
    "delta_range_source": f"{PAPER}, Section 3.3: 'Over our grid, Delta ranges from 70% to 90%'",
    "q_loss_path_max": 0.012,
    "q_loss_path_source": f"{PAPER}, Section 3.4: 'Most often, the Q-loss is below 0.5%, and in no "
                          "point of the grid does it exceed 1.2%'",
}

# Settings in which collusion cannot be an equilibrium. Section 4.1 and appendix A4.1.
CONTROLS = {
    "memoryless": {
        "delta": 0.185, "eq_on_path": 0.273, "q_loss_all": 0.013,
        "source": f"{APPENDIX}, Table A1 and Section A4.1 (k = 0, discount factor 0, alpha = 0.25; "
                  "profit gain 'less than 20%', equilibrium 'in slightly more than a quarter of the "
                  "sessions', Q-loss 'less than 2%'); three-decimal values from "
                  "AER_online_appendix_Rscripts/table_A1/table_A1.txt in the package",
        "beta_note": "The appendix text gives beta = 1e-4. The package's input file for this table "
                     "(table_A1/A_InputParameters.txt) has Beta = 25 with 25,000 iterations per "
                     "episode, which globals.f90 turns into beta = 25/25,000 = 1e-3. Both are run here.",
        "patient_note": "The authors never ran memoryless agents with a positive discount factor: "
                        "'With memoryless algorithms (k = 0), there is no loss of generality in "
                        "setting the discount factor to 0' (appendix A4.1), and globals.f90 overrides "
                        "any other value ('IF (DepthState0 .EQ. 0) delta = 0.d0').",
    },
    "myopic_0.35": {
        "delta": 0.16,
        "source": f"{PAPER}, Section 4.1: 'when delta = 0.35 it has already dropped from over 80% "
                  "to a modest 16%'",
    },
    "myopic_0": {
        "delta": 0.21,
        "source": f"{PAPER}, Section 4.1 and Figure 3: below delta = 0.35 'the average profit gain "
                  "turns back up as delta decreases further ... At any rate, the profit gain remains "
                  "small'. The text gives no number for delta = 0. 0.21 is read from the figure as "
                  "shipped in the package (AER_paper_Rscripts/figure_3/figure_3.pdf, a vector file): "
                  "the curve starts at y = 89.43 on an axis with 0.2 at y = 87.20 and 0.4 at "
                  "y = 123.79, which is 0.212. Read the same way the curve gives 0.165 at "
                  "delta = 0.35 and 0.849 at delta = 0.95, the two values the paper states in words",
    },
    "discretisation": f"{PAPER}, footnote 17: Delta is about -2% if the Nash price is approximated "
                      "from below on the 15-point grid and about 12% if from above",
}

# How the paper tests for equilibrium (Section 3.4), as implemented in the package.
EQUILIBRIUM_TEST = (
    "For each agent the 'true' Q-matrix is computed 'under the assumption that the rival uses his "
    "limit strategy'; the package (QL_routines.f90, computeQCell) evaluates each cell as: play "
    "that price once in that state, after which every agent, the deviator included, follows its "
    "own limit strategy. An agent is best responding in a state if its limit price attains the "
    "row maximum (EquilibriumCheck.f90), and a session is a Nash equilibrium if this holds for "
    "all agents in all states of the limit path. The Q-loss is (max - Q of the limit price) / |max| "
    "(QGapToMaximum.f90)."
)
