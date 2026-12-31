from dataclasses import dataclass, field


@dataclass
class SyntaxRule:
    subtitle: str
    description: str
    example_code: str = ""
    notes: str = ""


@dataclass
class SyntaxSectionDoc:
    section_key: str  # Must match PHYSICS_SECTIONS header (e.g. "CONSTANTS:"), or "" for general topics
    title: str
    overview: str = ""
    rules: list[SyntaxRule] = field(default_factory=list)


@dataclass
class MathFunctionDoc:
    name: str
    category: str  # Any label (e.g. "Calculus", "Elementary", "Constants", "Operators") — auto-populates the filter dropdown
    signature: str
    what_it_does: str
    where_it_comes_from: str
    example: str = ""


# ==============================================================================
# TAB 1: .physics FILE SYNTAX SECTIONS
# Each `section_key` matches a header in PHYSICS_SECTIONS in app.py.
# Add as many SyntaxRule(...) items inside each `rules` list as you need.
# ==============================================================================

SYNTAX_SECTIONS: list[SyntaxSectionDoc] = [
    SyntaxSectionDoc(
        section_key="CONSTANTS:",
        title="Constants",
        overview="Used as placeholders for numbers in input domains, differential equations, and boundary conditions",
        rules=[
            SyntaxRule(
                subtitle="Fixed Constants",
                description="Known or measured physical values",
                example_code="g = 9.81\nomega = 2 * pi",
                notes=(
                    "Fixed constants can be numbers or expressions using previously defined constants "
                    "and built-ins (pi, e, G, epsilon0)."
                ),
            ),
            SyntaxRule(
                subtitle="Built-in Constants",
                description="Predefined physical and mathematical constants available in every .physics file",
                example_code="period = 2 * pi / omega\nF = G * m1 * m2 / r^2",
                notes=(
                    "InitializeBuiltins() defines:\n"
                    "pi = 3.14159265358979323846\n"
                    "e = 2.71828182845904523536\n"
                    "G = 6.67430e-11\n"
                    "epsilon0 = 8.8541878188e-12"
                ),
            ),
            SyntaxRule(
                subtitle="Trainable Constants",
                description="Unknown values that are trained alongside the network",
                example_code="mu = ? (0.5)\nk = ?",
                notes=(
                    "If you omit the initial guess (k = ?), it defaults to 1.0. You can also pass an "
                    "expression inside ?(expr) for the initial guess.\n"
                    "Example: given position data for a ball over time, define friction mu = ?(0.5), "
                    "use it in your equations, and the solver discovers its value alongside the network.\n"
                    "During training, trainable constants update with Adam using cosine decay from "
                    "Unknown_Value_Learning_Rate down to min(Unknown_Value_Learning_Rate, Min_Learning_Rate), "
                    "with gradients clipped to [-50, 50]. They start updating strictly after "
                    "max(warmupEpochs, round(Epochs * Unknown_Value_Start_Fraction)) and can be held "
                    "fixed during L-BFGS via LBFGS_Freeze_Constants = 1."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="INPUTS:",
        title="Inputs",
        overview="Independent variables used in equations",
        rules=[
            SyntaxRule(
                subtitle="Declaration:",
                description="Defines independent variables and their domain",
                example_code="t : [a, b]\nx : [0, 2 * pi]",
                notes=(
                    "Bounds can be numeric expressions using constants or built-ins. Input names cannot "
                    "collide with already defined inputs, outputs, vector fields, subnetworks, or constants.\n"
                    "Fun Fact - The PINN normalizes all coordinates to [-1, 1] during training!"
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="OUTPUTS:",
        title="Outputs",
        overview="Scalar functions dependent on one or more input variable",
        rules=[
            SyntaxRule(
                subtitle="Single Variable:",
                description="Functions consisting of one input and one output dimension",
                example_code="f(x)\ng(x)",
                notes="The classic function notation introduced in Algebra I. The dependency list in parentheses is optional.",
            ),
            SyntaxRule(
                subtitle="Multi Variable:",
                description="Functions consisting of more than one input dimension and one output dimension",
                example_code="f(x, y, z)\nu(x, t)",
                notes=(
                    "Be careful not to confuse these with vector fields! This section is for scalar functions only. "
                    "Declared dependency lists are used by VECTOR_FIELDS: when resolving shared spatial axes."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="VECTOR_FIELDS:",
        title="Vector Fields",
        overview="Vector functions dependent on more than one scalar function",
        rules=[
            SyntaxRule(
                subtitle="Declaration:",
                description=(
                    "Vector fields group declared scalar functions from OUTPUTS: into a vector. "
                    "Each component must exist in OUTPUTS:, duplicates are disallowed, and the component "
                    "count must be between 1 and the number of declared INPUTS:."
                ),
                example_code="F(fx, fy, fz)",
                notes=(
                    "In the example code fx, fy, fz would be defined in OUTPUTS:\n"
                    "fx(x, y, z)\nfy(x, y, z)\nfz(x, y, z)\n"
                    "Axis mapping uses the intersection of component dependency lists when its length "
                    "matches the component count; otherwise it falls back to the first N inputs in INPUTS: order."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="DIFFERENTIAL_EQUATIONS:",
        title="Differential Equations",
        overview="Equation(s) that underlie or define a particular problem",
        rules=[
            SyntaxRule(
                subtitle="Declaration:",
                description="An equation of the form LHS = RHS relating unknown functions and their derivatives.",
                example_code="df/dx = f\nd2theta/dt2 = -(g / L) * sin(theta)\nd2u/dxdy = 0",
                notes=(
                    "Each equation is turned into a residual (LHS - RHS), squared, and averaged across "
                    "the collocation batch. Multiple equations are summed (use Rebalance_Equations = 1 "
                    "to balance their gradient norms automatically).\n"
                    "Derivatives support arbitrary orders (e.g., d3u/dx3) and mixed partials (d2u/dxdy); "
                    "omitting the order defaults to 1. The Math Reference tab covers all operators and functions."
                ),
            ),
            SyntaxRule(
                subtitle="Expressions & Autodiff Caveats:",
                description=(
                    "Supports +, -, *, /, ^, unary +/-, comparisons (<, >, <=, >=), and implicit "
                    "multiplication on the same line (e.g., 2x or k sin(x))."
                ),
                example_code="du/dt = (x > 0) * d2u/dx2",
                notes=(
                    "Brackets [ ] are only valid for [min, max] bounds; array indexing like u[0] is rejected.\n"
                    "Symbolic reverse-mode autodiff appends nodes to the tape for arbitrary derivative orders.\n"
                    "Caveats: comparisons (<, >, <=, >=) act as step masks with zero gradient; abs(u) uses "
                    "subgradient +1 at u = 0; pow with a tensor exponent reads only entry (0, 0); numeric "
                    "backward clamps |base| <= 1e-15 (and max(base, 1e-15) in log), whereas symbolic backward "
                    "has no 1e-15 guard; sqrt, ln, and division have no zero/epsilon guards in backward."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="BOUNDARY_CONDITIONS:",
        title="Boundary Conditions",
        overview="Exact hard-constrained known values for a given problem (header alias: BOUNDARY_POINTS:)",
        rules=[
            SyntaxRule(
                subtitle="Individual Boundary Conditions",
                description="A single known function output or single-axis derivative value",
                example_code="u(1, 2) = 5\ndf/dx(0) = 2\nd2u/dx2(0) = 0",
                notes=(
                    "Enforced as hard constraints via an RBF support-basis lifting layer (BoundaryConnection). "
                    "Only derivative orders 0, 1, and 2 are implemented (> 2 throws an error), and derivatives "
                    "must be along a single input axis (mixed partials like d2u/dxdy are rejected).\n"
                    "Target expressions are evaluated numerically at each point with input coordinates in scope "
                    "(subnetworks are not available in target expressions)."
                ),
            ),
            SyntaxRule(
                subtitle="Surface/Range Boundary Conditions",
                description="A surface or range of known function outputs or derivative values",
                example_code="u(1, [0, 1]) = sin(y)\nf(*, 0) = x",
                notes=(
                    "Each ranged axis [min, max] generates max(2, Boundary_Points_Per_Edge) evenly spaced points; "
                    "* expands to that input's full declared domain bounds. Multiple ranged axes form a Cartesian grid.\n"
                    "Points are grouped by (output, derivative order, derivative axis) and deduplicated when "
                    "squared Euclidean distance < 1e-18 (first spec wins)."
                ),
            ),
            SyntaxRule(
                subtitle="RBF Conditioning & rbfGamma",
                description="How BoundaryConnection scales the Gaussian RBF kernel width",
                example_code="rbfGamma = 1.0",
                notes=(
                    "For each output function with multiple constraints, effGamma = max(rbfGamma, 1.5 / minDistSq) "
                    "using the smallest normalized squared distance > 1e-14 between constraint points (otherwise "
                    "effGamma = rbfGamma). A 1e-6 diagonal jitter is added before inverting the m x m constraint matrix."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="DATA:",
        title="Data",
        overview="Imperfect experimental data used as a soft MSE anchor for the network",
        rules=[
            SyntaxRule(
                subtitle="Individual Data Points",
                description="A single known function output or single-axis derivative measurement",
                example_code="u(1, 2) = 5\ndf/dx(0) = 2",
                notes=(
                    "Uses the same soft MSE loss pipeline as CSV_DATA: without imposing hard BoundaryConnection "
                    "constraints. Unlike hard BCs, DATA: keeps duplicate points (no deduplication) and "
                    "differentiates iteratively without an order-2 cap (mixed partials are still rejected by the parser)."
                ),
            ),
            SyntaxRule(
                subtitle="Surface/Range Data Points",
                description="A surface or range of known function outputs or derivative values",
                example_code="u(1, [0, 1]) = sin(y)\nf(*, 0) = x",
                notes=(
                    "Each ranged axis expands to max(2, Boundary_Points_Per_Edge) evenly spaced points, and * "
                    "expands to the full declared input bounds. Target expressions evaluate numerically at each point.\n"
                    "Having any DATA: or CSV_DATA: batch enables Stage 1 data warmup (Data_Warmup_Fraction) and "
                    "Stage 2 PDE ramp (PDE_Ramp_Fraction). When there are multiple data batches, they are always "
                    "rebalanced against each other every Rebalance_Interval epochs (EMA 0.6 old + 0.4 new), "
                    "even if Rebalance_Equations = 0."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="NETWORK_VARIABLES:",
        title="Network Variables",
        overview=(
            "Configures training, architecture, sampling, rebalancing, L-BFGS polish, and evaluation. "
            "Unknown keys print a WARNING to stderr and are ignored. Boolean flags evaluate as value != 0.0."
        ),
        rules=[
            SyntaxRule(
                subtitle="Epochs",
                description="Number of Adam training epochs (L-BFGS steps run afterward if LBFGS_Steps > 0)",
                example_code="Epochs = 5000",
                notes="Integer, default: 500, clamped to >= 1.",
            ),
            SyntaxRule(
                subtitle="Points Per Batch",
                description="Number of collocation points used in one training epoch",
                example_code="Points_Per_Batch = 512",
                notes="Integer, default: 100, clamped to >= 1.",
            ),
            SyntaxRule(
                subtitle="Neurons Per Layer",
                description="Number of neurons in each hidden layer of the main network",
                example_code="Neurons_Per_Layer = 48",
                notes=(
                    "Integer, default: 32 (architecture defaults to {32, 32}), clamped to >= 1. "
                    "Must be set for Hidden_Layers to take effect; if set alone, layer count defaults to 2."
                ),
            ),
            SyntaxRule(
                subtitle="Hidden Layers",
                description="Number of hidden layers in the main network",
                example_code="Neurons_Per_Layer = 48\nHidden_Layers = 3",
                notes=(
                    "Integer, default: 2 (architecture defaults to {32, 32}), clamped to >= 1. "
                    "Gotcha: the parser only reads Hidden_Layers when Neurons_Per_Layer is also present—"
                    "setting Hidden_Layers by itself is silently ignored."
                ),
            ),
            SyntaxRule(
                subtitle="Activation Mode",
                description="Hidden-layer activation function for the main network (output layer is always linear)",
                example_code="Activation_Mode = 1\nActivation_Mode = 2",
                notes=(
                    "1 = SIREN (engine default!), 2 = tanh (any integer other than 1 or 2 falls back to 2).\n"
                    "Use 1 (SIREN) for high-frequency oscillation problems and 2 (tanh) for smooth general problems.\n"
                    "When Activation_Mode = 1, the engine multiplies Learning_Rate and Min_Learning_Rate by 0.2 "
                    "and divides the output layer's initial weights by omega0 when omega0 > 1.0."
                ),
            ),
            SyntaxRule(
                subtitle="omega0",
                description="Frequency scaling factor for SIREN hidden layers (main network and subnetworks)",
                example_code="omega0 = 1.0",
                notes=(
                    "Float, default: 1.0, clamped to >= 0.00001. Used with Activation_Mode = 1 (SIREN); "
                    "higher values (e.g., 30) suit very high-frequency functions. Also passed to subnetwork "
                    "hidden layers when Subnetwork_Activation_Mode = 1 (without output-layer 1/omega0 scaling)."
                ),
            ),
            SyntaxRule(
                subtitle="Learning Rate",
                description="Initial Adam learning rate before cosine decay begins",
                example_code="Learning_Rate = 0.05",
                notes=(
                    "Float, default: 0.05, clamped to >= 1e-10. Multiplied by 0.2 automatically when "
                    "the main network uses Activation_Mode = 1 (SIREN)."
                ),
            ),
            SyntaxRule(
                subtitle="Minimum Learning Rate",
                description="Cosine LR decay floor approached toward the end of Adam epochs",
                example_code="Min_Learning_Rate = 0.00001",
                notes=(
                    "Float, default: 1e-5, clamped to >= 1e-12. Also multiplied by 0.2 for SIREN.\n"
                    "Cosine decay runs from decayStart = int(Epochs * RAD_Start_Fraction) when "
                    "RAD_Start_Fraction > 0, or int(Epochs * 0.5) when RAD_Start_Fraction = 0."
                ),
            ),
            SyntaxRule(
                subtitle="Unknown Value Learning Rate & Start Fraction",
                description="Adam learning rate and start timing for trainable constants declared with ?",
                example_code="Unknown_Value_Learning_Rate = 0.02\nUnknown_Value_Start_Fraction = 0.0",
                notes=(
                    "Unknown_Value_Learning_Rate: default 0.02, clamped >= 1e-10 (decays to min(this, Min_Learning_Rate)).\n"
                    "Unknown_Value_Start_Fraction: default 0.0, clamped [0.0, 1.0]. Constants update strictly "
                    "when epoch > max(warmupEpochs, round(Epochs * Unknown_Value_Start_Fraction))."
                ),
            ),
            SyntaxRule(
                subtitle="Boundary Points Per Edge & rbfGamma",
                description="Point density for BC/DATA ranges and base RBF kernel width for hard BCs",
                example_code="Boundary_Points_Per_Edge = 15\nrbfGamma = 1.0",
                notes=(
                    "Boundary_Points_Per_Edge: integer, default 15, parser >= 1, runtime enforced >= 2 per ranged axis. "
                    "Keep BC counts balanced with Points_Per_Batch so constraints do not overwhelm PDE training.\n"
                    "rbfGamma: float, default 1.0 (overrides BoundaryConnection's 0.5 constructor default); "
                    "no parser clamp. Acts as a floor for effGamma = max(rbfGamma, 1.5 / minDistSq)."
                ),
            ),
            SyntaxRule(
                subtitle="Data Warmup, PDE Ramp & Data Weight",
                description="Controls Stage 1/Stage 2 weighting when DATA: or CSV_DATA: batches are present",
                example_code=(
                    "Data_Warmup_Fraction = 0.15\n"
                    "PDE_Ramp_Fraction = 0.10\n"
                    "Data_Weight = 10.0\n"
                    "Adaptive_Data_Weight = 1"
                ),
                notes=(
                    "Data_Warmup_Fraction: default 0.15, clamped [0.0, 0.99] — Stage 1 trains on data loss only (pdeScale = 0).\n"
                    "PDE_Ramp_Fraction: default 0.10, clamped [0.0, 0.99] — linearly ramps pdeScale from 0.01 to 1.0 "
                    "after warmup (jumps straight to 1.0 if round(Epochs * frac) <= 0).\n"
                    "Data_Weight: default 10.0, clamped >= 0.0 — fixed multiplier when Adaptive_Data_Weight = 0, "
                    "or base multiplier when Adaptive_Data_Weight = 1.\n"
                    "Adaptive_Data_Weight: bool, default 1 — rescales data weight toward "
                    "clamp(Data_Weight * (pdeScale * pdeGradNorm / dataGradNorm), 1e-2, 1e4) with EMA 0.8 old + 0.2 target."
                ),
            ),
            SyntaxRule(
                subtitle="Equation & Data Loss Rebalancing",
                description="Controls periodic gradient-norm balancing across multiple equations and data batches",
                example_code="Rebalance_Equations = 0\nRebalance_Interval = 10",
                notes=(
                    "Rebalance_Equations: bool, default 0. When 1 and there are > 1 PDE equations, rebalances "
                    "equation weights by clamped geometric-mean gradient-norm ratios [1e-3, 1e3], normalized to "
                    "keep the active weight sum, with EMA 0.6 old + 0.4 new.\n"
                    "Multiple DATA:/CSV_DATA: batches are always rebalanced regardless of Rebalance_Equations.\n"
                    "Rebalance_Interval: integer, default 10, clamped >= 1 (also runs on epoch == warmupEpochs + 1)."
                ),
            ),
            SyntaxRule(
                subtitle="Fixed Collocation & RAD/RAR Adaptive Sampling",
                description="Controls whether collocation points stay fixed pre-RAR and how RAD/RAR resamples",
                example_code=(
                    "Fixed_Collocation = 1\n"
                    "RAD_Start_Fraction = 0.5\n"
                    "RAR_Interval = 10\n"
                    "RAR_Candidate_Multiplier = 8\n"
                    "RAR_Min_Candidates = 4096"
                ),
                notes=(
                    "Fixed_Collocation: bool, default 1 (holds collocation batch fixed before RAR starts; 0 resamples "
                    "uniformly every non-warmup epoch).\n"
                    "RAD_Start_Fraction: float, default 0.5, clamped [0.0, 1.0]. 0.0 disables RAR/RAD (cosine LR "
                    "decay still starts at 0.5 * Epochs). With data batches, start is max(rarStart, warmupEpochs + 1).\n"
                    "RAR_Interval: integer, default 10, clamped >= 1 (epochs between post-start resamples).\n"
                    "RAR weighting computes combined residual sqrt(sum(w_k * r_k^2)), assigns weight "
                    "(r / max(mean, 1e-12))^1.5 + 1.0, and draws Points_Per_Batch points with replacement.\n"
                    "RAR_Candidate_Multiplier (default 8, >= 1) and RAR_Min_Candidates (default 4096, >= 1) "
                    "size the candidate pool (exact grid construction is implemented outside these docs, in domain.h)."
                ),
            ),
            SyntaxRule(
                subtitle="L-BFGS Polish Settings",
                description="Configures Stage 3 full-batch quasi-Newton polish after Adam finishes",
                example_code=(
                    "LBFGS_Steps = 200\n"
                    "LBFGS_History = 10\n"
                    "LBFGS_Tol = 1e-8\n"
                    "LBFGS_Freeze_Constants = 0\n"
                    "LBFGS_Fresh_Uniform = 1"
                ),
                notes=(
                    "LBFGS_Steps: integer, default 200, clamped >= 0 (0 disables Stage 3).\n"
                    "LBFGS_History: integer, default 10, clamped >= 1 (number of (s, y) curvature pairs kept).\n"
                    "LBFGS_Tol: float, default 1e-8, clamped >= 1e-15 (gradient L2-norm stop tolerance).\n"
                    "LBFGS_Freeze_Constants: bool, default 0 (1 holds trainable constants fixed during L-BFGS).\n"
                    "LBFGS_Fresh_Uniform: bool, default 1 (1 draws a fresh uniform batch; 0 reuses Adam/RAD points)."
                ),
            ),
            SyntaxRule(
                subtitle="Subnetwork Architecture",
                description="Architecture settings shared by all declared subnetworks",
                example_code=(
                    "Subnetwork_Hidden_Layers = 2\n"
                    "Subnetwork_Neurons_Per_Layer = 32\n"
                    "Subnetwork_Activation_Mode = 2"
                ),
                notes=(
                    "Defaults: 2 hidden layers (>= 1), 32 neurons per layer (>= 1), Activation Mode 2 (tanh; "
                    "only 1 or 2 accepted, other values fall back to 2). Output layer is always linear with 1 output."
                ),
            ),
            SyntaxRule(
                subtitle="Reproducibility & Evaluation Output",
                description="Random seed and evaluation grid/derivative flags",
                example_code=(
                    "Seed = -1\n"
                    "Eval_Grid_Points = 0\n"
                    "Include_Hessian = 1\n"
                    "Include_Laplacian = 1"
                ),
                notes=(
                    "Seed: integer (llround), default -1 (< 0 uses random_device; >= 0 sets deterministic seed).\n"
                    "Eval_Grid_Points: integer, default 0 (auto: targets 27000 points for 3D, 4000 otherwise), "
                    "clamped >= 0. Actual grid has stepsPerAxis^numInputs points where "
                    "stepsPerAxis = max(1, round(targetPoints^(1/numInputs))).\n"
                    "Include_Hessian (bool, default 1) and Include_Laplacian (bool, default 1) toggle those "
                    "outputs in both --eval queries and grid evaluation."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="CSV_DATA:",
        title="CSV Data",
        overview=(
            "Loads external CSV files as soft MSE data anchors during training "
            "(the same loss pipeline as DATA:, without imposing hard boundary constraints). "
            "You can manage datasets with the CSV_DATA import table below the editors "
            "or write entries directly in the .physics file."
        ),
        rules=[
            SyntaxRule(
                subtitle="Entry Format",
                description=(
                    "Each non-empty, non-comment line defines one CSV dataset using up to "
                    "three pipe-separated (|) segments: file path, column mapping, and options. "
                    "Comments start with # or //."
                ),
                example_code="path/to/file.csv | col1->target1, col2->target2 | max_rows=500",
                notes=(
                    "Relative paths are checked beside the .physics file first, then as given. "
                    "UTF-8 BOM characters on the first header are stripped automatically. "
                    "The first line must be a header row; duplicate headers map to the first column."
                ),
            ),
            SyntaxRule(
                subtitle="Auto-Mapping Headers",
                description=(
                    "Leave the mapping segment out (or blank) to automatically match CSV column "
                    "headers whose trimmed names equal a declared input, output, or single-axis "
                    "derivative like dtheta/dt or d2x/dt2."
                ),
                example_code="experiment.csv\nexperiment.csv | | max_rows=500",
                notes=(
                    "Unmatched columns are ignored. To pass options while keeping auto-mapping, "
                    "keep the empty middle segment between two pipes (| |). "
                    "Every declared variable in INPUTS: must be present, plus at least one output or derivative."
                ),
            ),
            SyntaxRule(
                subtitle="Explicit Column Mapping",
                description=(
                    "Map CSV column headers to physics targets using comma-separated "
                    "column->target pairs. Each input variable must be mapped exactly once, "
                    "and at least one output or derivative column must be mapped."
                ),
                example_code="kinematics.csv | time->t, pos->x, vel->dx/dt, accel->d2x/dt2, note->ignore",
                notes=(
                    "Valid targets are declared input names, output names, single-axis derivatives "
                    "in d<out>/d<in> or d<order><out>/d<in><order> form (mixed partials like d2u/dxdy "
                    "are not supported), or 'ignore' (case-insensitive) to skip a column. "
                    "Multiple CSV columns can map to the same output or derivative target. "
                    "In the Import CSV dialog, the dropdown lists outputs, inputs, and 1st/2nd derivatives."
                ),
            ),
            SyntaxRule(
                subtitle="Quoting Special Characters",
                description=(
                    "Wrap a file path or CSV column name in double quotes if it contains "
                    "commas (,), pipes (|), arrows (->), or double quotes (\"). "
                    "Escape literal double quotes inside a quoted field by doubling them (\"\")."
                ),
                example_code='"my data/run, 1.csv" | "time (s)"->t, "flux ""A"""->u',
                notes="Spaces alone do not require quoting, since outer whitespace is trimmed automatically.",
            ),
            SyntaxRule(
                subtitle="Options (max_rows)",
                description=(
                    "Use the third segment for comma-separated key=value options. "
                    "Currently max_rows=<N> is supported to cap the number of points loaded per target."
                ),
                example_code="sensor_log.csv | t->t, u->u | max_rows=250",
                notes=(
                    "max_rows must be an integer >= 0 (0 or omitted loads all valid rows). "
                    "It applies separately to each (output, derivative order, axis) target; "
                    "when exceeded, rows are uniformly subsampled from first to last."
                ),
            ),
            SyntaxRule(
                subtitle="Row Filtering & Invalid Values",
                description=(
                    "Blank rows and non-finite or non-numeric cells (text, empty cells, NaN, Inf) "
                    "are skipped rather than halting training."
                ),
                example_code="t,x,y\n0.0,1.0,2.5\n0.1,1.1,\n0.2,bad,3.0",
                notes=(
                    "If any mapped input cell on a row is missing or invalid, the whole row is skipped. "
                    "If only a target cell is missing or invalid, the other valid targets on that row are still kept. "
                    "CSV data is not loaded during live --eval point queries."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="SUBNETWORKS:",
        title="Subnetworks",
        overview=(
            "Declares auxiliary neural networks trained jointly alongside the main PINN and "
            "trainable constants. Each subnetwork maps one or more scalar inputs to a single "
            "scalar output, letting the solver discover unknown functions (such as diffusivity "
            "or forcing laws) directly from physics equations and data."
        ),
        rules=[
            SyntaxRule(
                subtitle="Declaration",
                description=(
                    "Specify a unique name, one or more argument names in parentheses, a colon, "
                    "and one [min, max] bound pair per argument separated by commas. "
                    "Each subnetwork input is normalized to [-1, 1] using these bounds."
                ),
                example_code="D(u) : [0, 1]\nk(x, y) : [0, 1], [-pi, pi]",
                notes=(
                    "Subnetwork names cannot collide with inputs, outputs, vector fields, constants, "
                    "built-ins, or other subnetworks. Bounds can use numeric expressions (like -pi or L). "
                    "Argument names label the subnetwork graph axes; any scalar expressions can be passed at call sites."
                ),
            ),
            SyntaxRule(
                subtitle="Calling in Differential Equations",
                description=(
                    "Call a declared subnetwork inside DIFFERENTIAL_EQUATIONS: just like a built-in "
                    "function, passing the exact number of scalar arguments it expects."
                ),
                example_code="du/dt = D(u) * d2u/dx2",
                notes=(
                    "Arguments can be outputs, inputs, constants, or scalar expressions (e.g., D(u + 0.1)); "
                    "numeric constants are automatically broadcast to match batched points. "
                    "Multi-row values such as vector fields are not allowed as subnetwork arguments. "
                    "Subnetworks are evaluated in differential equations, not in BOUNDARY_CONDITIONS: or DATA: target expressions."
                ),
            ),
            SyntaxRule(
                subtitle="Architecture & Training (NETWORK_VARIABLES:)",
                description=(
                    "Control the size and activation function of all subnetworks in NETWORK_VARIABLES:. "
                    "Every subnetwork ends with a linear 1-output layer and trains with Adam (and L-BFGS)."
                ),
                example_code=(
                    "Subnetwork_Hidden_Layers = 2\n"
                    "Subnetwork_Neurons_Per_Layer = 32\n"
                    "Subnetwork_Activation_Mode = 2"
                ),
                notes=(
                    "Defaults are 2 hidden layers, 32 neurons per layer, and Activation Mode 2 (tanh). "
                    "Mode 1 uses SIREN and shares the main network's omega0 (without the main output layer's "
                    "1/omega0 scaling); any value other than 1 or 2 falls back to 2.\n"
                    "Subnetworks pause during Stage 1 data warmup and then train with Adam using step "
                    "(epoch - warmupEpochs) at the main network's current learning rate (including SIREN's 0.2x scale "
                    "when the main network uses Mode 1)."
                ),
            ),
            SyntaxRule(
                subtitle="Visualization & Saved Projects",
                description=(
                    "After training, subnetworks with 1 to 3 inputs are evaluated on a uniform grid "
                    "over their declared bounds and added to the Output Graph source dropdown as "
                    "'Subnetwork: <name>'."
                ),
                example_code="f(x, y, z) : [0, 1], [0, 1], [0, 1]",
                notes=(
                    "Grid resolutions are 200 points (1D), 35x35 (2D), and 15x15x15 (3D). "
                    "Subnetworks with 4+ inputs still train and save in the model JSON and .pinn project, "
                    "but are not plotted. Point queries on a subnetwork interpolate from its sampled grid "
                    "rather than running live --eval."
                ),
            ),
        ],
    ),
    SyntaxSectionDoc(
        section_key="",
        title="CLI Flags & Training Stages",
        overview="Command-line flags supported by the solver binary and how its three-stage training pipeline runs",
        rules=[
            SyntaxRule(
                subtitle="CLI Flags",
                description="Optional flags passed after the .physics file path",
                example_code=(
                    "main problem.physics --save-pre-lbfgs pre.json --save-model final.json\n"
                    "main problem.physics --lbfgs-from pre.json --no-grid\n"
                    "main problem.physics --eval final.json 0.5 1.0"
                ),
                notes=(
                    "--eval <model.json> <x1> ... <x_N>: must appear directly as argv[2]; skips training flags "
                    "and CSV_DATA:, queries one point (gradient, divergence, and curl on; Hessian/Laplacian follow "
                    "Include_Hessian and Include_Laplacian), prints JSON, and exits.\n"
                    "--save-pre-lbfgs <path>: saves model JSON after Adam and before L-BFGS (skipped with --lbfgs-from).\n"
                    "--save-model <path>: saves final model JSON after stdout output finishes.\n"
                    "--lbfgs-from <path>: loads model JSON (preserving adaptive_data_weight if present), skips Adam, "
                    "and jumps straight to L-BFGS.\n"
                    "--no-grid: skips the evaluation grid output printed after {\"type\":\"complete\"}.\n"
                    "Unknown flags log a warning to stderr and are ignored."
                ),
            ),
            SyntaxRule(
                subtitle="Three-Stage Training Pipeline",
                description="How Adam warmup, PDE ramp/RAD, and L-BFGS polish run together",
                example_code="Data_Warmup_Fraction = 0.15\nPDE_Ramp_Fraction = 0.10\nLBFGS_Steps = 200",
                notes=(
                    "Stage 1 (Data Warmup, only when DATA:/CSV_DATA: present): epochs 1..round(Epochs * Data_Warmup_Fraction) "
                    "train strictly on data loss (pdeScale = 0.0) while subnetworks and trainable constants stay paused.\n"
                    "Stage 2 (Adam + PDE Ramp + Optional RAD/RAR): pdeScale ramps linearly from 0.01 to 1.0 over "
                    "round(Epochs * PDE_Ramp_Fraction); rebalancing runs at warmupEpochs + 1 and every Rebalance_Interval; "
                    "RAR runs from max(rarStart, warmupEpochs + 1) every RAR_Interval; cosine LR decay starts at decayStart.\n"
                    "Stage 3 (L-BFGS Polish, when LBFGS_Steps > 0): locks collocation points, sets pdeScale = 1.0, "
                    "freezes loss weights (uses Data_Weight if Adaptive_Data_Weight = 0, otherwise keeps the accumulated "
                    "or checkpointed weight), and runs Armijo backtracking (c1 = 1e-4, up to 20 halvings from alpha = 1.0). "
                    "Skips curvature updates unless sy > 1e-10 * sqrt(ss * yy) and yy > 1e-24; stops on grad_tol, "
                    "line_search_failed, non_finite_grad, stalled (3 steps with |dLoss| <= 1e-12 * max(1, |prevLoss|)), "
                    "or max_steps; restores bestTheta so it cannot regress below Adam."
                ),
            ),
        ],
    ),
]


# ==============================================================================
# TAB 2: ENGINE MATH FUNCTIONS, OPERATORS & CONSTANTS
# Append MathFunctionDoc(...) entries below. Categories are generated dynamically.
# ==============================================================================

MATH_REFERENCE: list[MathFunctionDoc] = [
    MathFunctionDoc(
        name="sin",
        category="Trigonometry",
        signature="sin(u)",
        what_it_does="Oscillating wave starting at 0. Used in the SIREN activation mode.",
        where_it_comes_from="Has many definitions including:\nThe ratio of the length of the opposite side (from an angle) to the hypotenuse in a right triangle\nThe y component of a point on the unit circle at an angle theta\nsin(z) = ((e^iz) - (e^-iz))/(2i) comes from Euler's formula\nRange: [-1, 1]",
        example="sin(u) = 0",
    ),
    MathFunctionDoc(
        name="cos",
        category="Trigonometry",
        signature="cos(u)",
        what_it_does="Oscillating wave starting at 1. Can be rewritten as a shifted sin function.",
        where_it_comes_from="Has many definitions including:\nThe ratio of the length of the adjacent side (to an angle) to the hypotenuse in a right triangle\nThe x component of a point on the unit circle at an angle theta\ncos(z) = ((e^iz) + (e^-iz))/(2) comes from Euler's formula\nRange: [-1, 1]",
        example="cos(u) = 0",
    ),
    MathFunctionDoc(
        name="tan",
        category="Trigonometry",
        signature="tan(u)",
        what_it_does="Repeating, always increasing function with an infinite number of vertical asymptotes",
        where_it_comes_from="Has many definitions including:\nThe ratio of the length of the opposite side (from an angle) to the adjacent side (to an angle) in a right triangle\nThe slope of a line from the origin to a point on the unit circle at an angle theta\ntan(x) = sin(x)/cos(x)\ntan(z) = -i((e^iz) - (e^-iz))/((e^iz) + (e^-iz))\nRange: (-inf, inf)",
        example="tan(u) = 2",
    ),
    MathFunctionDoc(
        name="tanh",
        category="Hyperbolic Trigonometry",
        signature="tanh(u)",
        what_it_does="S shaped function with lim x -> -inf = -1, lim x -> inf = 1. Used in the tanh activation mode",
        where_it_comes_from="Has many definitions including:\nHyperbolic trig functions come from inputting 'ix' into normal trig functions\nsin(ix) = isinh(x), cos(ix) = cosh(x), tan(ix) = itanh(x)\nThe ratio of hyperbolic sin to hyperbolic cos: sinh(x)/cosh(x)",
        example="tanh(u) = .5",
    ),
    MathFunctionDoc(
        name="exp",
        category="Exponentials/Logarithms",
        signature="exp(u)",
        what_it_does="Exponential function of base e. Raises e to the power of the input.",
        where_it_comes_from="Definitions of e:\nlim x->inf (1+(1/x))^x\nsum n=0->inf (1/n!)\nDefinition of e^x:\nThe function whose derivative is itself\nd/dx (e^x) = e^x",
        example="exp(u) = 1",
    ),
    MathFunctionDoc(
        name="ln",
        category="Exponentials/Logarithms",
        signature="ln(u)",
        what_it_does="Logarithm of base e. The Natural Logarithm. (No zero/epsilon guard in backward pass.)",
        where_it_comes_from="Addition/Subtraction Rule:\nln(a)+ln(b) = ln(ab)\nln(a)-ln(b) = ln(a/b)\nMultiplication Rule:\naln(b) = ln(b^a)\nChange of Base:\nln(a)/ln(b) = log_b(a)\nDerivative: d/dx ln(f(x)) = f'(x)/f(x)",
        example="ln(u) = 1",
    ),
    MathFunctionDoc(
        name="^",
        category="Powers",
        signature="u^(p)",
        what_it_does="Raises u to the p power. (If p is a tensor Value, only entry (0, 0) is read.)",
        where_it_comes_from=(
            "Geometrically raising a number 'u' to a power 'p' is creating a 'p' dimensional shape with sides of length 'u'\n"
            "Derivative: p * u^(p-1)\n"
            "Autodiff note: numeric backward clamps |u| <= 1e-15 (and max(u, 1e-15) in log), "
            "while symbolic backward has no 1e-15 guard."
        ),
        example="u^(2) = 1",
    ),
    MathFunctionDoc(
        name="sqrt",
        category="Powers",
        signature="sqrt(u)",
        what_it_does="Raises u to the 1/2 power. (No zero/epsilon guard in backward pass: divides by 2 * sqrt(u).)",
        where_it_comes_from="sqrt(u) finds the side lengths of a square with area u",
        example="sqrt(u) = 5",
    ),
    MathFunctionDoc(
        name="abs",
        category="Miscellaneous",
        signature="abs(u)",
        what_it_does="The magnitude of a number. (Autodiff subgradient is +1 at u = 0.)",
        where_it_comes_from="abs(u) finds how far away from 0 u is. For positive numbers abs(u) = u. For negative numbers abs(u) = -u",
        example="abs(u) = 1",
    ),
    MathFunctionDoc(
        name="Gradient",
        category="Calculus",
        signature="gradient(u) | grad(u) | nabla(u)",
        what_it_does="Returns a vector field ([numInputs x N]) pointing in the direction of steepest increase",
        where_it_comes_from="Requires a scalar (1-row) function. For V(x, y, z), gradient(V) = (dV/dx, dV/dy, dV/dz).",
        example="gradient(V) = -E",
    ),
    MathFunctionDoc(
        name="Divergence",
        category="Calculus",
        signature="divergence(u) | div(u)",
        what_it_does="How much a vector field spreads out at a given point",
        where_it_comes_from=(
            "For F(fx, fy, fz), divergence(F) = dfx/dx + dfy/dy + dfz/dz (returns a scalar field).\n"
            "Row count must match mapped axes (for named vector fields) or input dimension (for unnamed expressions)."
        ),
        example="divergence(F) = 10",
    ),
    MathFunctionDoc(
        name="Laplacian",
        category="Calculus",
        signature="laplacian(u) | lap(u)",
        what_it_does="How much a function's value differs from the average value of its surrounding neighbors",
        where_it_comes_from=(
            "Requires a scalar (1-row) function. Computed as divergence(gradient(f, x), x, allAxes). "
            "Its output is a scalar field."
        ),
        example="laplacian(V) = 10",
    ),
    MathFunctionDoc(
        name="Curl",
        category="Calculus",
        signature="curl(u)",
        what_it_does="How much a vector field twists or rotates around a point (2D and 3D only)",
        where_it_comes_from=(
            "Derived from the determinant. For 2D fields, returns the scalar dF1/dx0 - dF0/dx1; "
            "for 3D fields, returns a 3-row vector field."
        ),
        example="curl(V) = F",
    ),
    MathFunctionDoc(
        name="Arithmetic Operators",
        category="Operators",
        signature="a + b | a - b | a * b | a / b | -a | +a",
        what_it_does="Elementwise arithmetic on scalars and tensors (implicit multiplication supported on the same line, e.g., 2x or k sin(x)).",
        where_it_comes_from="Standard real arithmetic. Note: division has no zero/epsilon guard in the backward pass.",
        example="du/dt = -2k u + x / (1 + x^2)",
    ),
    MathFunctionDoc(
        name="Comparison Operators",
        category="Operators",
        signature="a < b | a > b | a <= b | a >= b",
        what_it_does="Returns a boolean for scalar operands or a 0/1 mask tensor when either operand is a Value tensor.",
        where_it_comes_from="Piecewise step masks usable inside equations. Non-differentiable: gradient through comparisons is zero.",
        example="du/dt = (x > 0) * (-u)",
    ),
    MathFunctionDoc(
        name="pi",
        category="Constants",
        signature="pi",
        what_it_does="Ratio of a circle's circumference to its diameter.",
        where_it_comes_from="Built-in constant from InitializeBuiltins(): 3.14159265358979323846",
        example="x : [0, 2 * pi]",
    ),
    MathFunctionDoc(
        name="e",
        category="Constants",
        signature="e",
        what_it_does="Euler's number, the base of the natural logarithm.",
        where_it_comes_from="Built-in constant from InitializeBuiltins(): 2.71828182845904523536",
        example="u(0) = e^2",
    ),
    MathFunctionDoc(
        name="G",
        category="Constants",
        signature="G",
        what_it_does="Newtonian gravitational constant (SI units, m^3 kg^-1 s^-2).",
        where_it_comes_from="Built-in constant from InitializeBuiltins(): 6.67430e-11",
        example="d2r/dt2 = -G * M / r^2",
    ),
    MathFunctionDoc(
        name="epsilon0",
        category="Constants",
        signature="epsilon0",
        what_it_does="Vacuum permittivity / electric constant (SI units, F/m).",
        where_it_comes_from="Built-in constant from InitializeBuiltins(): 8.8541878188e-12",
        example="divergence(E) = rho / epsilon0",
    ),
]