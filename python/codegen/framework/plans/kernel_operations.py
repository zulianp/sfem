"""The floating-point operations of an emitted kernel, counted in its text.

`KernelDiagnostics` publishes what one element costs, and `Op::flops_apply()` and every rate
printed from it stand on that number.  A model of the loops has to know every variant an emitter
prints, and it did not: it was right for 7 of 431 host kernels, and off by factors from 0.24 to 6.
So the kernel itself is read: its loops with their bounds, the helpers it calls with their template
arguments, and the arithmetic in them.

What counts is what a lane, or a device thread, executes: an operation of the host outside the
lane loops is done once for a block of elements and is left out.  Integers, addresses and the
quotients of two literals are no floating-point operations; a loop over step lengths counts once,
and of a choice that depends on the data both sides, as a vector computes them.

`tests/test_kernel_operations.py` runs kernels with a scalar that counts its operations and
compares.
"""

import dataclasses
import re


@dataclasses.dataclass(frozen=True)
class Operations:
    """Operations by kind, in the order `KernelOperations` of `kernel_diagnostics.hpp` has them."""

    add: int = 0
    mul: int = 0
    div: int = 0
    sqrt: int = 0
    pow: int = 0
    exp: int = 0
    log: int = 0
    trig: int = 0

    def __add__(self, other):
        return Operations(*(a + b for a, b in zip(self.counts(), other.counts())))

    def __mul__(self, times):
        return Operations(*(times * a for a in self.counts()))

    def counts(self):
        return dataclasses.astuple(self)

    @property
    def flops(self):
        return sum(weight * count for weight, count in zip(WEIGHTS, self.counts()))


#: What an operation counts in a rate, in additions, by kind.
WEIGHTS = (1, 1, 8, 12, 16, 20, 20, 24)


#: The function a call is counted as.  `sfem_rcbrt` is a power, `sfem_log1p` a logarithm.
_CALLS = {
    "sqrt": "sqrt", "pow": "pow", "cbrt": "pow", "sfem_rcbrt": "pow", "exp": "exp",
    "log": "log", "log1p": "log", "sfem_log1p": "log", "sfem_log1p_scalar": "log",
    "sin": "trig", "cos": "trig", "tan": "trig", "asin": "trig", "acos": "trig", "atan": "trig",
    "atan2": "trig", "sinh": "trig", "cosh": "trig", "tanh": "trig",
}

#: Calls without arithmetic: geometry and scratch pointers, the tables of `ref_*` and `quad_*`, and what subtracts
#: in single precision only.
_WITHOUT_ARITHMETIC = re.compile(r"ageom_stream|is_same|thread_scratch|sfem_less_first|ref_\w+|quad_\w+")

_INTEGER_POWER = re.compile(r"pow_(m?)(\d+)$")
_NAME = re.compile(r"[A-Za-z_]\w*")
_NUMBER = re.compile(r"(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?[fFlLuU]*")
_LITERAL = r"(?:s_t|T)\(-?[\d.]+(?:e[-+]?\d+)?\)"
_LITERAL_QUOTIENT = re.compile(r"\(?%s\s*/\s*%s\)?" % (_LITERAL, _LITERAL))
_LOOP = re.compile(r"for \((?:const )?\w+ (\w+) = ([^;]+); \1 < ([^;]+); ((?:[^()]|\([^()]*\))*)\)")
#: Statements without floating-point arithmetic: integers, and pointers, which are addresses.
_NO_ARITHMETIC = re.compile(
    r"\s*(static |static_assert\b|typedef |using |if\b|(const )?(int|bool|ptrdiff_t|size_t|idx_t|count_t|element_idx_t)\b[^*]|"
    r"(const )?\w+ \*|element\[)"
)
_SPACE = re.compile(r"\s*")
_CONSTANT = re.compile(r"static constexpr int (\w+) = ([^;]+);")
_TEMPLATE_CALL = re.compile(r"((?:\w+::)*)(\w+)<([^<>;()]*)>(?:::(?:template )?(\w+)(?:<([^<>;()]*)>)?)?\(")
_FUNCTION = re.compile(
    r"template <([^>]*)>\s*(?:static |inline |SFEM_INLINE |__host__ |__device__ |__forceinline__ |__global__ )*"
    r"(void|int|T|s_t)\s+(?:SFEM_GENERATED_LAUNCH_BOUNDS\(\d+\) )?(\w+)\("
)
_STRUCT = re.compile(r"template <([^>]*)>\s*struct (\w+)<([^>]*)> \{")
#: What a device's walk is handed (`emitters/device_walk.py`): its kernel is the method of one micro element.
_WALKED = re.compile(r"template <typename Lattice, typename s_t(?:, bool ALONG = true)?>\s*struct (\w+_kernel) \{")
_OF_ONE_ELEMENT = re.compile(r"void (?:element|energies)\(")


#: What a block is handed for the tables of its basis where it takes one point at a time.
_POINT = "TrilinearPoint<s_t>"

_BRACKETS = {pair: re.compile("[%s]" % re.escape(pair)) for pair in ("{}", "()", "[]")}


def _matching(text, start, pair="{}"):
    """The index after the bracket that closes the one at `start`."""
    depth = 0
    for match in _BRACKETS[pair].finditer(text, start):
        depth += 1 if match.group(0) == pair[0] else -1
        if depth == 0:
            return match.end()
    raise ValueError("no closing '%s'" % pair[1])


def _statement_end(text, index):
    """The index after the statement at `index`: a block, a loop with its body, or up to `;`."""
    index = _SPACE.match(text, index).end()
    if text[index] == "{":
        return _matching(text, index)
    loop = _LOOP.match(text, index)
    return _statement_end(text, loop.end()) if loop else text.index(";", index) + 1


def _parameter_names(declaration):
    return tuple(part.split("=")[0].split()[-1] for part in declaration.split(",") if part.strip())


def _defaults(declaration):
    return {part.split("=")[0].split()[-1]: part.split("=")[1].strip()
            for part in declaration.split(",") if "=" in part}


#: The visits of a walk of macro elements (`emitters/macro_traversal.py`), and what each is where
#: a macro element is one element: its shape and the element once, its nodes one after the other.
_VISITS = (
    (re.compile(r"Lattice::shapes\([^\[]*\[&\]\([^)]*\) \{"), "{"),
    (re.compile(r"Lattice::elements\([^\[]*\[&\]\([^)]*\) \{"), "{"),
    (re.compile(r"Lattice::nodes\([^\[]*\[&\]\(const int (\w+), const bool \w+\) \{"), r"for (int \1 = 0; \1 < NS; ++\1) {"),
)
_AT_THE_STATE = re.compile(r"if \(nsteps == 1 && steps\[0\] == s_t\(0\)\) \{")
_SHARED_OR_NOT = re.compile(r"if \(inside \|\| [^{]*\) \{")
_OF_THE_SHAPE = re.compile(r"const auto &of_shape = Lattice::geometry\([^;]*;")
_WHOLE_BLOCK = re.compile(r"const \w+ \*const RSTR \w+ = sfem::codegen::whole_block<VS>\([^;]*;")
#: An energy's sum over the elements, by grains of them: an addition each.
_GRAINS = (
    (re.compile(r"for \(int (\w+) = 0; \1 < n_filled; \1 \+= GRAIN\) \{"), "{"),
    (re.compile(r"(\w+) = first; \1 < MIN\(first \+ GRAIN, n_filled\)"), r"\1 = 0; \1 < ne"),
)
_WALK_LANES = re.compile(r"(< )(?:VS|n_filled|n_along)(; \+\+)")
_CLEARED_NODE = re.compile(r"for \(int i = 0; i < N[CO] \* VS; \+\+i\) pk_out[^;]*;")


def _along_a_direction(text):
    """A stepped energy without its short cut for the state alone: the record is of a step."""
    match = _AT_THE_STATE.search(text)
    while match:
        text = text[: match.start()] + text[_matching(text, match.end() - 1) :]
        match = _AT_THE_STATE.search(text)
    return text


def _walk_of_elements(text):
    """A walk as what it does for one element of a mesh, without the visitors: what is counted."""
    if "Lattice::" not in text:
        return text
    for visit, statement in _VISITS:
        match = visit.search(text)
        while match:
            end = _matching(text, match.end() - 1)
            text = text[: match.start()] + match.expand(statement) + text[match.end() : end] + text[end:].lstrip(");")
            match = visit.search(text)
    match = _SHARED_OR_NOT.search(text)
    while match:  # The same addition on both sides, atomic on one.
        end = _matching(text, match.end() - 1)
        text = text[: match.start()] + text[match.end() - 1 : end] + text[_matching(text, text.index("{", end)) :]
        match = _SHARED_OR_NOT.search(text)
    for grain, element in _GRAINS:
        text = grain.sub(element, text)
    for no_arithmetic in (_OF_THE_SHAPE, _WHOLE_BLOCK, _CLEARED_NODE):
        text = no_arithmetic.sub("", text)
    text = text.replace("n_macro_nodes; ++", "NS; ++")
    return _WALK_LANES.sub(r"\1ne\2", text)


def _without_comments(text):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"(\*(?:const )?\w+\[[^\]]*\]) = \{[^{}]*\};", r"\1;", text)  # a list of addresses
    return re.sub(r"^\s*#[^\n]*$", "", text, flags=re.M)


def _integer_root(value, exponent):
    return next(root for root in range(1, value + 1) if root**exponent >= value)


def _integer(expression, constants):
    """The value of an integer expression of template arguments and constants."""
    names = {name: value for name, value in constants.items() if isinstance(value, int)}
    names.update(integer_root=_integer_root, ipow=pow)
    if not expression or re.search(r"[^\w\s()+*/%,-]", expression) or any(
        name not in names for name in _NAME.findall(expression)
    ):
        raise ValueError("'%s' is not a constant" % expression)
    return int(eval(expression.replace("/", "//"), {"__builtins__": {}}, names))


@dataclasses.dataclass(frozen=True)
class _Function:
    parameters: tuple
    defaults: dict
    body: str
    #: Whether it returns a number, computed from its arguments, or fills arrays.
    is_value: bool
    #: The structure a method belongs to; its other methods are called by their bare names.
    owner: str = ""
    #: Whether it takes one point in the place of the tables of a basis (`emitters/device_points.py`), and is
    #: what a block calls that is handed one: its other form of the same name takes the tables.
    at_a_point: bool = False


class KernelSources:
    """The templates of a set of emitted sources, by name."""

    def __init__(self, sources):
        self._functions = {}
        self._at_a_point = {}
        self._methods = {}
        self._memo = {}
        for source in sources:
            text = _walk_of_elements(_along_a_direction(_without_comments(source)))
            inside = []
            for match in _STRUCT.finditer(text):
                end = _matching(text, match.end() - 1)
                inside.append((match.end(), end))
                pattern = tuple(part.strip() for part in match.group(3).split(","))
                for name, function in self._definitions(text[match.end() : end]):
                    self._methods.setdefault((match.group(2), name), {}).setdefault(
                        pattern, dataclasses.replace(function, owner=match.group(2)))
            for match in _WALKED.finditer(text):
                end = _matching(text, match.end() - 1)
                inside.append((match.end(), end))
                structure = text[match.end() : end]
                method = structure.index("{", _OF_ONE_ELEMENT.search(structure).end())
                constants = "".join(m.group(0) for m in _CONSTANT.finditer(structure[:method]))
                self._functions[match.group(1)] = _Function(
                    (), {}, constants + structure[method + 1 : _matching(structure, method) - 1], False
                )
            for name, function in self._definitions(text, inside):
                (self._at_a_point if function.at_a_point else self._functions).setdefault(name, function)

    @staticmethod
    def _definitions(text, inside=()):
        heads = [(m.start(), m.end(), *m.groups()) for m in _FUNCTION.finditer(text)]
        heads += [(m.start(), m.end(), "", *m.groups())
                  for m in re.finditer(r"(?:SFEM_INLINE|__forceinline__) (void|T|s_t) (\w+)\(", text)
                  if not any(begin <= m.start() < end for begin, end, *_ in heads)]
        for start, end, declaration, returned, name in heads:
            if any(begin <= start < stop for begin, stop in inside):
                continue
            close = _matching(text, end - 1, "()")
            brace = re.compile(r"\s*\{").match(text, close)
            if brace:
                yield name, _Function(_parameter_names(declaration), _defaults(declaration),
                                      text[brace.end() : _matching(text, brace.end() - 1) - 1],
                                      returned in ("T", "s_t"),
                                      at_a_point="const %s *const" % _POINT in text[end:close])

    def names(self):
        return self._functions.keys()


    def operations(self, name, by_lanes, arguments=()):
        """What one element costs in this kernel, or one call in this helper."""
        return self._call(self._functions[name], arguments, {}, by_lanes, False)

    def _call(self, function, arguments, constants, by_lanes, in_lane):
        bound = dict(constants)
        for parameter, value in function.defaults.items():
            bound[parameter] = value
        bound.update(zip(function.parameters, arguments))
        for parameter, value in tuple(bound.items()):
            if isinstance(value, str):
                try:
                    bound[parameter] = _integer(value, bound)
                except ValueError:
                    del bound[parameter]
        bound[""] = function.owner
        bound[_POINT] = constants.get(_POINT, 0) or int("const %s at_q(" % _POINT in function.body)
        key = (id(function), tuple(sorted(bound.items(), key=str)), by_lanes, in_lane)
        if key not in self._memo:
            self._memo[key] = self._block(function.body, bound, by_lanes, in_lane)
        return self._memo[key]

    def _block(self, text, constants, by_lanes, in_lane):
        constants = dict(constants)
        total = Operations()
        index = 0
        while index < len(text):
            loop = _LOOP.search(text, index)
            upto = loop.start() if loop else len(text)
            for statement in re.split(r"[;{}]", text[index:upto]):
                constant = _CONSTANT.match(statement.strip() + ";")
                if constant:
                    try:
                        constants[constant.group(1)] = _integer(constant.group(2), constants)
                    except ValueError:
                        pass
                    continue
                total += self._statement(statement, constants, by_lanes, in_lane)
            if not loop:
                break
            end = _statement_end(text, loop.end())
            body = text[loop.end() : end]
            first, bound, step = loop.group(2), loop.group(3), loop.group(4)
            elements = bound in ("nelements", "element_end", "share.end")
            lanes = bound == "ne" or (elements and step.startswith("++"))
            if lanes or elements or bound.startswith("nsteps"):
                trips = (None,)
            else:
                trips = range(_integer(first, constants), _integer(bound, constants))
            inner = in_lane or lanes
            if loop.group(1) not in re.sub(r"\[[^\]]*\]", "", "".join(
                    m.group(0) for m in _LOOP.finditer(body))):
                total += self._block(body, constants, by_lanes, inner) * len(trips)
            else:  # an inner loop's bound depends on this index
                for value in trips:
                    total += self._block(body, dict(constants, **{loop.group(1): value}), by_lanes, inner)
            index = end
        return total

    def _statement(self, text, constants, by_lanes, in_lane):
        total = Operations()
        arithmetic, after = "", 0
        for match in _TEMPLATE_CALL.finditer(text):
            if not (match.group(2) in self._functions and self._functions[match.group(2)].is_value):
                # It fills arrays: its arguments are values, addresses and offsets.
                arithmetic += text[after : match.end() - 1]
                after = _matching(text, match.end() - 1, "()")
            _, name, arguments, method, method_arguments = match.groups()
            arguments = tuple(part.strip() for part in arguments.split(","))
            values = tuple(self._value(part, constants) for part in arguments)
            if method and (name, method) in self._methods:
                for pattern, function in self._methods[(name, method)].items():
                    if all(not part.isdigit() or int(part) == value for part, value in zip(pattern, values)):
                        inner = {"ND" if p.isdigit() else p: v for p, v in zip(pattern, values) if isinstance(v, int)}
                        extra = tuple(self._value(part.strip(), constants) for part in (method_arguments or "").split(","))
                        total += self._call(function, extra, inner, by_lanes, in_lane)
                        break
                else:
                    raise ValueError("no specialisation %s<%s>" % (name, ", ".join(arguments)))
            elif not method and name in self._functions:
                point = {_POINT: constants[_POINT]}
                function = self._at_a_point.get(name) if point[_POINT] else None
                total += self._call(function or self._functions[name], values, point, by_lanes, in_lane)
            elif not method and (constants[""], name) in self._methods:
                total += self._call(self._sibling(name, constants), values, constants, by_lanes, in_lane)
            elif not _WITHOUT_ARITHMETIC.fullmatch(name):
                raise ValueError("no definition of '%s' to count" % match.group(0)[:-1])
        if (by_lanes and not in_lane) or _NO_ARITHMETIC.match(text):
            return total
        return total + self._arithmetic(arithmetic + text[after:], constants, by_lanes)

    def _sibling(self, name, constants):
        return next(function for pattern, function in self._methods[(constants[""], name)].items()
                    if all(not part.isdigit() or int(part) == constants["ND"] for part in pattern))

    @staticmethod
    def _value(part, constants):
        try:
            return _integer(part, constants)
        except ValueError:
            return part

    def _arithmetic(self, text, constants, by_lanes):
        counts = dict.fromkeys((f.name for f in dataclasses.fields(Operations)), 0)
        total = Operations()
        text = _LITERAL_QUOTIENT.sub(" 1 ", text)
        previous = ""
        index = 0
        while index < len(text):
            character = text[index]
            if character.isspace():
                index += 1
                continue
            if character == "[":
                index = _matching(text, index, "[]")
                previous = "]"
                continue
            token = _NAME.match(text, index) or _NUMBER.match(text, index)
            if token:
                index, previous = token.end(), token.group(0)
                if text[index : index + 1] == "(":
                    power = _INTEGER_POWER.match(previous)
                    if power:
                        counts["mul"] += int(power.group(2)) - 1
                        counts["div"] += bool(power.group(1))
                    elif previous in _CALLS:
                        counts[_CALLS[previous]] += 1
                    elif previous == "atomicAdd":
                        counts["add"] += 1
                    elif _WITHOUT_ARITHMETIC.fullmatch(previous):
                        pass
                    elif previous in self._functions and not self._functions[previous].parameters[1:]:
                        total += self._call(self._functions[previous], (), constants, by_lanes, True)
                    elif previous.startswith("sfem_"):
                        raise ValueError("no definition of '%s' to count" % previous)
                continue
            binary = previous and (previous[-1].isalnum() or previous[-1] in "_)]") and previous != "return"
            if character in "+-":
                if text[index : index + 2] == "->":
                    index += 1
                elif text[index + 1 : index + 2] in ("=", character):
                    counts["add"] += text[index + 1] == "="
                    index += 1
                elif binary:
                    counts["add"] += 1
            elif character == "*" and binary:
                counts["mul"] += 1
            elif character == "/":
                counts["div"] += 1
            previous = character
            index += 1
        return total + Operations(**counts)


#: The kernels a record describes, by geometry: a form's product and its energy at step lengths, as a
#: walk or as a loop over the elements, and the kernel of a mixed space.
_KERNELS = {
    "affine": (
        "%s_macro_a_msoa_impl",
        "%s_steps_macro_a_msoa_impl",
        "%s_a_msoa_impl",
        "%s_steps_a_msoa_impl",
        "%s_macro_a_msoa_kernel",
        "%s_steps_macro_a_msoa_kernel",
        "%s_affine_mesh_mixed_impl",
    ),
    "isoparametric": (
        "%s_macro_i_msoa_impl",
        "%s_steps_macro_i_msoa_impl",
        "%s_i_msoa_impl",
        "%s_steps_i_msoa_impl",
        "%s_macro_i_msoa_kernel",
        "%s_steps_macro_i_msoa_kernel",
        "%s_isoparametric_mesh_mixed_impl",
    ),
}

_RECORD = re.compile(r"static const KernelDiagnostics (\w+?)_e?soa_diagnostics_data = \{.*?\n\};", re.S)


def operations_placeholder(geometry):
    """What an emitter prints in a record where the operations go; no kernel is complete yet."""
    return "/* %s operations */" % geometry


def with_counted_operations(files):
    """The emitted files, `{path: source}`, with the operations of its kernels in every record.

    An element whose kernels exist for one geometry only runs them on every mesh.
    """
    marks = tuple(operations_placeholder(geometry) for geometry in _KERNELS)
    recorded = [path for path, source in files.items() if marks[0] in source]
    if not recorded:
        return files
    suffixes = (".cpp", ".hpp") if recorded[0].endswith(".cpp") else (".cu", ".cuh", ".hip")
    sources = KernelSources(source for path, source in sorted(files.items()) if path.endswith(suffixes))
    by_lanes = recorded[0].endswith(".cpp")

    def counted(record):
        kernels = {
            geometry: next((name % record.group(1) for name in names if name % record.group(1) in sources.names()), None)
            for geometry, names in _KERNELS.items()
        }
        if not any(kernels.values()):
            raise ValueError("a diagnostics record without a kernel: '%s'" % record.group(1))
        text = record.group(0)
        for geometry, kernel in kernels.items():
            operations = sources.operations(kernel or next(filter(None, kernels.values())), by_lanes)
            text = text.replace(operations_placeholder(geometry), ", ".join(map(str, operations.counts())))
        return text

    return {
        path: _RECORD.sub(counted, source) if path in recorded else source for path, source in files.items()
    }
