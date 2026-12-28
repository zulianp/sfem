"""What a generated kernel contains that is not the computation.

A generated kernel is a hot loop over elements, and the standing rule for this
tree is that it stays lean: no validation in the element loop, no temporaries
nothing reads, no aliases that merely rename a value the kernel already has.
This measures the three departures from that rule that were found by surveying
the shipped tree, so each can be gated rather than re-found.

    python -m codegen.framework.tools.codegen_snapshot capture /tmp/gen
    python -m codegen.framework.tools.lean_audit /tmp/gen

**Dead assignments.**  A transitive dead-store scan over every emitted function
body.  The case that motivated it: a block form of a coupled system is handed
every field the system has, and the emitter staged each field's value *and*
gradient because the system as a whole used both.  The (p_w, p_w) block of
`two_phase_flow` reads p_c's value and never its gradient, so three gradient
accumulators were zero-filled, run over every trial function, mapped to the
physical element with a divide each, and dropped -- 28 of the 64 accumulate
statements in that kernel's trial loop.

**Single-statement lane loops.**  The lane loop is the vectorised inner loop.
Opening a fresh one per component emits a `#pragma omp simd` region per
component for stores that belong in one loop; a three-dimensional Jacobian
produced nine in a row.

**Per-kernel wrappers around shared helpers.**  `KernelDiagnostics` carries
free functions that take the record; wrapping each of them once per kernel per
precision published a name for a call the caller can already spell.
"""

import argparse
import collections
import glob
import os
import re
import sys


_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
_KEYWORDS = frozenset(
    "const static int double float void for while if else return break case"
    " default struct template typename inline sizeof true false".split()
)

_DECLARATION = re.compile(
    r"(?:const )?(?:s_t|double|float|int|idx_t|ptrdiff_t|count_t|real_t|geom_t)"
    r"\s+(\w+)(?:\[[^\]]*\])?\s*(?:=\s*(.*))?;$"
)
_WRITE = re.compile(r"(\w+)(\[[^;]*\])?\s*(?:\+=|=)\s*(.*);$")

_LANE_LOOP = re.compile(
    r"( *)#pragma omp simd\n *for \(int lane = 0; lane < ne; \+\+lane\) \{\n"
    r" *([^\n]*)\n *\}\n"
)


#: What a survey reads, keyed on the tree it is asked about.  The device sources
#: are the same generated kernels under a different suffix, so they are the same
#: measurement over a different file set rather than a second audit: leaving them
#: out is why 278 device kernels named a work-item count nothing read while the
#: host budget stood at zero.
_SOURCE_SUFFIXES = {False: ("*.cpp", "*.hpp"), True: ("*.cu", "*.cuh")}


def source_files(generated, device=False):
    return sorted(
        path
        for suffix in _SOURCE_SUFFIXES[bool(device)]
        for path in glob.glob(os.path.join(generated, "**", suffix), recursive=True)
    )


def function_bodies(source):
    """Every brace-matched function body in one source, with its name."""
    pattern = re.compile(
        r"\n(?:template <[^>]*>\n)?(?:static )?(?:SFEM_INLINE )?"
        r"[\w:<>,\*& ]+\s+(\w+)\([^;]*?\)\s*\{"
    )
    for match in pattern.finditer(source):
        open_brace = source.index("{", match.start())
        depth = 0
        index = open_brace
        while index < len(source):
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        yield match.group(1), source[open_brace : index + 1]


_CONSTANT = re.compile(r"^\s*static constexpr int (\w+)\s*=")
_SIGNATURE = re.compile(
    r"\n(?:template <[^>]*>\n)?(?:static )?(?:SFEM_INLINE )?"
    r"[\w:<>,\*& ]+\s+\w+\((?P<params>[^;]*?)\)\s*\{"
)
_PARAMETER = re.compile(r"(\w+)\s*(?:\[[^\]]*\])?\s*$")
#: The trailing identifier of an *unnamed* parameter is its type, and a local
#: declaration picked up by the signature pattern carries an initializer, so
#: neither is a named parameter that nothing reads.
#:
#: `RSTR` is here because a pointer parameter ends in the restrict macro rather
#: than in its type, so an unnamed one reads as a parameter called `RSTR`.  That
#: went unseen while every such signature also had a body mentioning `RSTR` --
#: `const g_t *const RSTR x = points[0];` in an isoparametric kernel -- because
#: the word-boundary search below then found the macro and called the parameter
#: read.  A kernel that stopped aliasing coordinates lost the token and the
#: audit reported five placeholders per file as ignored parameters, which is
#: the opposite of what leaving them unnamed means.
_TYPE_NAMES = frozenset(
    """void bool char short int long float double unsigned signed size_t
    ptrdiff_t idx_t geom_t real_t count_t element_idx_t int16_t uint16_t
    s_t g_t compressed_t metric_tensor_t RSTR""".split()
)


def _block_depths(lines):
    """The brace depth entering and leaving each line."""
    entering, leaving, depth = [], [], 0
    for line in lines:
        entering.append(depth)
        depth += line.count("{") - line.count("}")
        leaving.append(depth)
    return entering, leaving


#: The hand-written code that is instantiated with the generated structs.
_LIBRARY = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "src", "frontend", "ops")
)
_LIBRARY_SUFFIXES = (".hpp", ".cpp", ".cuh", ".cu")


def _member_reads(paths):
    reads = set()
    for path in paths:
        if path.endswith(_LIBRARY_SUFFIXES):
            with open(path, encoding="utf-8", errors="replace") as stream:
                reads.update(re.findall(r"\b(\w+)::(\w+)\b", stream.read()))
    return frozenset(reads)


def library_member_reads(library=_LIBRARY):
    """`(qualifier, name)` of every `<qualifier>::<name>` in the hand-written operators."""
    paths = []
    for base, folders, names in os.walk(library):
        folders[:] = [folder for folder in folders if folder != "generated"]
        paths.extend(os.path.join(base, name) for name in names)
    return _member_reads(paths)


def shared_header_member_reads(generated):
    """The same of the headers every material shares: a template of one reads the structs of another."""
    return _member_reads(entry.path for entry in os.scandir(generated) if entry.is_file())


def _is_shared_header(relative):
    """Whether every material shares this file of the tree: their kernels read its structs."""
    return not os.path.dirname(relative) or os.path.dirname(relative) == "cuda"


#: What the library calls a struct that defines `point`, a material's function at a quadrature
#: point.  The elements and their folds have other names there (`El`, `Element`, `Fold`, ...).
_POINT_STRUCT_NAMES = frozenset(("M", "P"))


def _read_as_a_member(name, opener, block, library_reads):
    """Whether the library reads this member of the struct, under a name the struct goes by."""
    if not re.match(r"\s*(?:template <[^>]*>\s*)?struct\b", opener):
        return False
    has_point = re.search(r"\bpoint\(", block) is not None
    return any(
        read == name and (qualifier in _POINT_STRUCT_NAMES) == has_point
        for qualifier, read in library_reads
    )


def unused_constants(source, library_reads=frozenset()):
    """`static constexpr int` declarations nothing in their own block reads.

    The block ends at the line whose own brace takes the depth back below the
    declaration's, so a later function's use of the same name does not keep a
    dead one alive.  A name read through a qualified reference -- the boundary
    reference-data structs publish `NS` and `NQ` and are read as
    `<struct><s_t>::NS` from outside -- is a class member, not a dead local.
    `library_reads` are the qualified reads of the hand-written code (`library_member_reads`).
    """
    lines = source.split("\n")
    entering, leaving = _block_depths(lines)
    for index, line in enumerate(lines):
        match = _CONSTANT.match(line)
        if match is None:
            continue
        name = match.group(1)
        if re.search(r"::%s\b" % re.escape(name), source):
            continue
        end = len(lines)
        for following in range(index + 1, len(lines)):
            if leaving[following] < entering[index]:
                end = following
                break
        if not re.search(r"\b%s\b" % re.escape(name), "\n".join(lines[index + 1 : end])):
            start = index
            while start > 0 and entering[start] >= entering[index]:
                start -= 1
            if _read_as_a_member(name, lines[start], "\n".join(lines[start:end]), library_reads):
                continue
            yield name, index + 1


def unused_parameters(source):
    """Named parameters of a definition that its body never reads.

    This is what `-Wextra -Werror` rejects under `SFEM_ENABLE_DEV_MODE`, and
    what the `(void)name;` discards used to hide.  Naming nothing instead says
    the same thing to the compiler without a statement to carry it.
    """
    for match in _SIGNATURE.finditer(source):
        open_brace = source.index("{", match.start())
        depth, index = 0, open_brace
        while index < len(source):
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        body = source[open_brace : index + 1]
        # A constructor's member-initialiser list is part of its definition, and
        # the parameter pattern above swallows it: `Impl(const T &space) :
        # space(space) {}` parses as one parameter with an empty body, so the
        # `space` the initialiser reads looks unread.  That is not what
        # `-Wextra -Werror` sees -- the compiler counts the initialiser as a use
        # -- and this audit exists to say what the compiler would.  Every
        # generated `Op` has one such constructor, which is why every material
        # contributed one entry per target to the count.
        parameters = match.group("params")
        # A call whose last argument is a lambda -- `groups().begin_step(t, dt,
        # [this](const real_t *const x, const int slot) {` -- ends like a
        # definition, and the pattern takes the call for one.  A parameter list
        # holds neither a member call nor a lambda introducer.
        if re.search(r"\)\s*\.|\]\s*\(", parameters):
            continue
        separator = parameters.find(") :")
        if separator >= 0:
            body = parameters[separator:] + body
            parameters = parameters[:separator]
        for parameter in parameters.split(","):
            parameter = parameter.strip()
            if "=" in parameter or len(parameter.split()) < 2:
                continue
            declared = _PARAMETER.search(parameter)
            if declared is None:
                continue
            name = declared.group(1)
            if name in _KEYWORDS or name in _TYPE_NAMES:
                continue
            if not re.search(r"\b%s\b" % re.escape(name), body):
                yield name


#: The names an emitter spells by hand for the loop structure around a kernel,
#: rather than deriving from a stream or a field.  A body that reads one of them
#: without declaring it or taking it as a parameter does not compile, and no
#: measurement here saw that: `unused_parameters` is its mirror and catches only
#: the declared-and-unread direction.
#:
#: The list is closed rather than a free-variable analysis, which would have to
#: know every type, global and helper name in scope.  These five are the ones
#: the loop lowering owns, so they are the ones a change to the loop lowering
#: can leave dangling -- as removing the work-item count did: `ageom_stream`
#: kept taking `ne` after the SIMT mesh loop stopped declaring it, and 11 device
#: translation units failed on `identifier "ne" is undefined` while every host
#: gate was green, because the host mesh loop still declares it.
#: `VS` is deliberately absent: it is a template parameter, and a member
#: function of a class template reads the enclosing struct's parameter list,
#: which a signature-local search cannot see -- 14 false positives in the two
#: shared micro-kernel headers.  The names here are locals the loop lowering
#: declares in the body itself.
_WORK_ITEM_NAMES = ("ne", "evb", "lane", "q")


def undeclared_work_item_names(source):
    """Loop-structure names a body reads but neither declares nor is given."""
    for match in _SIGNATURE.finditer(source):
        open_brace = source.index("{", match.start())
        depth, index = 0, open_brace
        while index < len(source):
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        body = source[open_brace : index + 1]
        given = match.group("params") + match.group(0)
        for name in _WORK_ITEM_NAMES:
            word = r"\b%s\b" % name
            if not re.search(word, body):
                continue
            if re.search(word, given):
                continue
            # A declaration, a `for (int name = ...)` head or a template
            # parameter all introduce it; only a bare read is the defect.
            if re.search(r"(?:\w+|>)\s+\**%s\b\s*(?:=|;|\)|\[)" % name, body):
                continue
            yield name


_DISCARD = re.compile(r"^\s*\(void\)(\w+);\s*$", re.M)


def void_discards(source):
    """`(void)name;` statements: a kernel apologising for what it declares.

    The statement exists only to stop `-Wextra -Werror` complaining about a
    name nothing reads, which means the declaration was the mistake.  A
    parameter that is part of the ABI and genuinely unread should carry no
    name; a constant nothing reads should not be declared.
    """
    return [match.group(1) for match in _DISCARD.finditer(source)]


_ELEMENT_ARRAY = re.compile(
    r"(\w+)\[(\d+)\]\s*=\s*\{\s*(elements\[\d+\](?:\s*,\s*elements\[\d+\])*)\s*\}"
)
_ELEMENT_INDEX = re.compile(r"elements\[(\d+)\]")


def kernel_permutations(source):
    """Node-ordering permutations built inside a kernel rather than at the ABI.

    A micro-kernel is written against the lexicographic basis, so an element
    whose mesh numbers its nodes otherwise reconciles the two in a forwarding
    wrapper and the kernel itself reorders nothing.

    A selection is not a permutation and is not counted: a mixed element's
    coarser field lives on some of the cell's nodes, and saying which -- 0, 2,
    6, 8, 18, 20, 24, 26 for the pressure of a lexicographic HEX27_HEX8 pair --
    is the element's shape rather than an order to be undone.  The two are told
    apart by what the indices are: a permutation uses exactly 0..N-1 of its own
    length, a selection draws N indices out of a wider range.
    """
    permutations = []
    for match in _ELEMENT_ARRAY.finditer(source):
        name, extent, body = match.group(1), int(match.group(2)), match.group(3)
        indices = [int(value) for value in _ELEMENT_INDEX.findall(body)]
        if len(indices) != extent or sorted(indices) != list(range(extent)):
            continue
        if name.startswith("proteus_"):
            continue
        permutations.append((name, extent))
    permutations.extend(_staged_gather_permutations(source))
    return permutations


#: A staged gather: `b<name>[<slot>][lane] = <source>[bev<node>[lane] ...`.
_STAGED_GATHER = re.compile(
    r"\b(?P<buffer>[A-Za-z_][A-Za-z0-9_]*)\[(?P<slot>\d+)\]\[lane\]\s*=\s*"
    r"[A-Za-z_][A-Za-z0-9_]*\[bev(?P<node>\d+)\[lane\]"
)


def _staged_gather_permutations(source):
    """The same reordering, folded into a gather's indices instead of an array.

    A wrapper that builds `idx_t *proteus_elements[8]` is visible to the scan
    above; writing `bu_data[6][lane] = ux[bev3[lane] * u_stride]` is the same
    permutation with the same effect and was not, which is how an inexact HEX8
    kernel came to reorder its own nodes while the budget stayed at zero.  The
    measure was narrower than the rule it was written to enforce.

    Identity is not a permutation and is not counted, so a kernel already
    written against its mesh's own order -- every simplex, and every `PROTEUS_*`
    element -- contributes nothing.
    """
    by_buffer = {}
    for match in _STAGED_GATHER.finditer(source):
        nodes = by_buffer.setdefault(match.group("buffer"), [])
        node = int(match.group("node"))
        if node not in nodes:
            nodes.append(node)
    permutations = []
    for buffer, nodes in sorted(by_buffer.items()):
        if sorted(nodes) != list(range(len(nodes))):
            continue
        if nodes == list(range(len(nodes))):
            continue
        permutations.append((buffer, len(nodes)))
    return permutations


def dead_assignments(body):
    """Assignments in this body whose result nothing reads, transitively.

    A name becomes live when it appears anywhere that is not a definition of
    it: an index, a call argument, a scatter, a return.  Liveness then
    propagates backwards through the definitions until it stops moving, and
    what is left unlive is dead.
    """
    lines = body.split("\n")
    definitions = {}
    order = []
    live = set()
    for index, line in enumerate(lines):
        statement = line.strip()
        declaration = _DECLARATION.match(statement)
        if declaration and declaration.group(2) is not None:
            definitions[declaration.group(1)] = index
            order.append(
                (
                    declaration.group(1),
                    index,
                    set(_IDENTIFIER.findall(declaration.group(2))) - _KEYWORDS,
                )
            )
            continue
        write = _WRITE.match(statement)
        if write and write.group(1) in definitions:
            order.append(
                (
                    write.group(1),
                    index,
                    set(_IDENTIFIER.findall(write.group(3))) - _KEYWORDS,
                )
            )
            continue
        live |= set(_IDENTIFIER.findall(statement)) - _KEYWORDS
    changed = True
    while changed:
        changed = False
        for name, _index, uses in order:
            if name in live and not uses <= live:
                live |= uses
                changed = True
    return [
        (name, lines[index].strip())
        for name, index, _uses in order
        if name not in live
    ]


def lane_loop_runs(source):
    """Lengths of back-to-back single-statement lane loops in one source."""
    matches = list(_LANE_LOOP.finditer(source))
    runs = []
    index = 0
    while index < len(matches):
        end = index
        while (
            end + 1 < len(matches)
            and matches[end + 1].start() - matches[end].end() <= 1
        ):
            end += 1
        runs.append(end - index + 1)
        index = end + 1
    return runs


_WORK_ITEM_LOOP_OPEN = re.compile(
    r"for \(int (lane|scatter) = 0; \1 < ne; \+\+\1\) \{"
)
_INNER_LOOP_OPEN = re.compile(r"for \(\w[\w ]* (\w+) = ")
_INNER_DECLARATION = re.compile(
    r"(?:const )?(?:[\w:]+ )*?\**(?:const )?(?:RSTR )?(\w+)\s*(?:\[[^\]]*\])?\s*="
)
_SUBSCRIPT = re.compile(r"([A-Za-z_]\w*)\[([^\[\]]+)\]")


_DECLARED_TYPES = (
    "s_t double float int idx_t ptrdiff_t count_t real_t geom_t uint16_t"
    " compressed_t g_t"
).split()


def _declares_extent(line, name):
    """Whether this line declares `name` with an extent rather than reading it."""
    return re.search(
        r"\b(?:%s)\s+(?:\*\s*)?(?:const\s+)?(?:RSTR\s+)?%s\s*\["
        % ("|".join(_DECLARED_TYPES), re.escape(name)),
        line,
    ) is not None


def lane_loop_invariants(body):
    """Index arithmetic inside a work-item loop that does not depend on it.

    The lane loop is the vectorised inner loop, so everything in it is paid once
    per element.  A subscript the lane does not enter is the same address every
    iteration: `grad_ref_x[q * NS + test]` is one value and
    `bout_data[shape * NC + d]` is one row, and both belong above the loop --
    named once, leaving `gx` and `bout_row[lane]` inside.  The compiler will
    usually hoist them, but the generated text is what is read and reviewed, and
    the standing shape rule for this tree is that the offsets are hoisted.

    An expression that mentions a name introduced *inside* the work-item loop is
    not invariant and is not counted -- a loop opened there, or a value read
    there.  A packed gather's `pk_u[d * max_nodes_per_pack + packed_node]` looks
    invariant until one notices that `packed_node` is the element's own node,
    read from the connectivity a line above.
    """
    found = []
    lines = body.split("\n")
    depth = None
    index = None
    inner = set()
    for line in lines:
        opening = _WORK_ITEM_LOOP_OPEN.search(line)
        if opening is not None and depth is None:
            index = opening.group(1)
            depth = line.count("{") - line.count("}")
            inner = set()
            continue
        if depth is None:
            continue
        for match in _INNER_LOOP_OPEN.finditer(line):
            inner.add(match.group(1))
        for name, expression in _SUBSCRIPT.findall(line):
            # `s_t jac[ND * ND];` is a declaration: the brackets are the extent,
            # not an address computed per element, and there is nothing to hoist.
            if _declares_extent(line, name):
                continue
            symbols = set(_IDENTIFIER.findall(expression))
            if index in symbols or symbols & inner:
                continue
            # A bare constant or a bare name is already one address.
            if re.fullmatch(r"\s*\d+\s*", expression):
                continue
            if re.fullmatch(r"\s*[A-Za-z_]\w*\s*", expression):
                continue
            found.append("%s[%s]" % (name, expression.strip()))
        declaration = _INNER_DECLARATION.search(line)
        if declaration is not None:
            inner.add(declaration.group(1))
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            depth = None
            index = None
    return found


#: Wrappers that took a `KernelDiagnostics` record and called a free function
#: on it, once per kernel per precision.  Nothing referenced them.
WRAPPED_HELPER_SUFFIXES = ("_print_rate", "_arithmetic_intensity")


def wrapped_helper_entry_points(source):
    """`extern "C"` entry points that only wrap a shared diagnostics helper."""
    names = []
    for match in re.finditer(r'^extern "C" [\w:\* ]+?\**(\w+)\(', source, re.M):
        name = match.group(1)
        if any(
            name.endswith(suffix) or name.endswith(suffix + "_float")
            for suffix in WRAPPED_HELPER_SUFFIXES
        ):
            names.append(name)
    return names


def survey(generated, device=False):
    """Every measurement, over one generated tree -- its host sources, or its device ones."""
    library_reads = library_member_reads() | shared_header_member_reads(generated)
    tree_reads = library_reads | _member_reads(source_files(generated, device=device))
    reads = {False: library_reads, True: tree_reads}
    dead = []
    runs = collections.Counter()
    runs_by_file = collections.defaultdict(list)
    wrappers = []
    constants = []
    parameters = []
    undeclared = []
    discards = []
    permutations = []
    invariants = []
    for path in source_files(generated, device=device):
        with open(path, encoding="utf-8") as stream:
            source = stream.read()
        relative = os.path.relpath(path, generated)
        for name, body in function_bodies(source):
            for symbol, statement in dead_assignments(body):
                dead.append((relative, name, symbol, statement))
            invariants.extend(
                (relative, name, subscript)
                for subscript in lane_loop_invariants(body)
            )
        constants.extend(
            (relative, name, line) for name, line in unused_constants(source, reads[_is_shared_header(relative)])
        )
        parameters.extend((relative, name) for name in unused_parameters(source))
        undeclared.extend(
            (relative, name) for name in undeclared_work_item_names(source)
        )
        discards.extend((relative, name) for name in void_discards(source))
        permutations.extend(
            (relative, name, extent) for name, extent in kernel_permutations(source)
        )
        for length in lane_loop_runs(source):
            runs[length] += 1
            if length > 1:
                runs_by_file[relative].append(length)
        wrappers.extend((relative, name) for name in wrapped_helper_entry_points(source))
    return {
        "dead": dead,
        "lane_loop_runs": runs,
        "lane_loop_runs_by_file": dict(runs_by_file),
        "wrapped_helpers": wrappers,
        "unused_constants": constants,
        "unused_parameters": parameters,
        "undeclared_work_item_names": undeclared,
        "void_discards": discards,
        "kernel_permutations": permutations,
        "lane_loop_invariants": invariants,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", help="a generated tree")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument(
        "--device",
        action="store_true",
        help="survey the .cu/.cuh sources instead of the host ones",
    )
    args = parser.parse_args(argv)

    result = survey(args.generated, device=args.device)
    print("kernel permutations:         %d" % len(result["kernel_permutations"]))
    for row in result["kernel_permutations"][: args.limit]:
        print("    %s: %s[%d]" % row)
    print("(void) discards:              %d" % len(result["void_discards"]))
    for row in result["void_discards"][: args.limit]:
        print("    %s: %s" % row)
    print("unused constants:            %d" % len(result["unused_constants"]))
    for row in result["unused_constants"][: args.limit]:
        print("    %s:%d: %s" % (row[0], row[2], row[1]))
    print("unused parameters:           %d" % len(result["unused_parameters"]))
    for row in result["unused_parameters"][: args.limit]:
        print("    %s: %s" % row)
    print("undeclared loop names:       %d" % len(result["undeclared_work_item_names"]))
    for row in result["undeclared_work_item_names"][: args.limit]:
        print("    %s: %s" % row)
    print("dead assignments:            %d" % len(result["dead"]))
    for row in result["dead"][: args.limit]:
        print("    %s: %s: %s" % (row[0], row[1], row[3][:90]))
    runs = result["lane_loop_runs"]
    print(
        "single-statement lane loops: %d in %d runs"
        % (sum(length * count for length, count in runs.items()), sum(runs.values()))
    )
    for length in sorted(runs, reverse=True)[:6]:
        print("    %2d in a row: %d" % (length, runs[length]))
    print("wrapped diagnostics helpers: %d" % len(result["wrapped_helpers"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
