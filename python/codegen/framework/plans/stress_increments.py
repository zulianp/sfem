"""A stress as the sum of what its terms have gained since rest.

`mu (F - F^-T)` is zero at rest because 1 cancels against 1.  Formed as written it carries an
error of eps * mu whatever the strain, so a strain of 1e-8 leaves half the digits.  Shakeri,
Ghaffari, Thompson and Brown (Stable numerics for finite-strain elasticity, arXiv 2401.13196)
derive by hand, law by law, the forms in which nothing of size one is subtracted.  Here the same
is done to the expressions: where the terms of a stress cancel at rest, each term `t` is replaced
by `t - t(rest)`, taken through its products and quotients exactly,

    a b - a0 b0 = (a - a0) b + a0 (b - b0),        a / J - a0 = ((a - a0) - a0 (J - 1)) / J,

down to the components of the displacement gradient, which are their own increments.  These are
the rules of divided differences, with rest as one of the two points.

The sums a stress is made of -- `J`, the cofactors, `C`, its invariants -- are named first and
differenced once.  One that others read, as `C` in its trace, is its value at rest plus its
increment in all of them, so that nobody needs both `C` and `C - 1`.  What all the entries share is
then collected in front of what is their own.
"""

from functools import lru_cache

import sympy as sp
from sympy.core.parameters import distribute

from codegen.framework.symbolic.fields import is_quadrature_symbol


def stress_from_rest(entries, variables):
    """`entries` without the constants that cancel at rest.  The same functions, exactly.

    `variables` are the expressions the stress is a function of: the components of the displacement
    gradient, or of the deformation gradient written in them.  At rest their symbols are zero.
    Returned as they are if no term cancels at rest.
    """
    symbols = dict.fromkeys(
        symbol
        for variable in variables
        for symbol in sorted(sp.sympify(variable).free_symbols, key=str)
    )
    return _stress_from_rest(tuple(sp.sympify(entry) for entry in entries), tuple(symbols))


@lru_cache(maxsize=256)
def _stress_from_rest(entries, gradient):
    """Every element of a material asks for the same few stresses."""
    return _Stress(entries, gradient).from_rest() or entries


class _NoIncrement(Exception):
    """An expression whose increment this module can't take."""


def _products(expression):
    """The terms of an expression, products distributed over sums."""
    return sp.Add.make_args(sp.expand_mul(expression))


class _Stress:
    def __init__(self, entries, gradient):
        self.gradient = tuple(gradient)
        #: symbol -> its value at rest, for whatever changes with the gradient
        self.rest = {symbol: sp.S.Zero for symbol in self.gradient}
        #: name -> the sum it stands for, and the other way round
        self.definition, self.name_of = {}, {}
        #: name of a sum -> name of its increment
        self.increments = {}
        #: the names of what the entries have in front, once collected
        self.factors = []
        #: the names every entry reads: they are combined with each other first
        self.shared = frozenset()
        self.entries = tuple(_products(self._named(entry)) for entry in entries)
        self._restate_sums_of_sums()
        self.shared = self._read_by_every_entry(self.entries)

    def from_rest(self):
        """The entries in increments, or `None` if nothing cancels.

        Decided per material parameter: only terms with the same one can cancel for every value of
        it.  And for all entries at once, so that they keep sharing their factors.
        """
        by_parameter = []
        for terms in self.entries:
            groups = {}
            for term in terms:
                groups.setdefault(self._parameters(term), []).append(term)
            by_parameter.append(groups)

        rewritten = {}
        for parameter in dict.fromkeys(key for groups in by_parameter for key in groups):
            groups = [groups.get(parameter, []) for groups in by_parameter]
            if any(self._cancels(terms) for terms in groups):
                try:
                    rewritten[parameter] = self._increments_of_groups(groups)
                except _NoIncrement:
                    continue
        if not rewritten:
            return None
        entries = [
            sp.Add(
                *(
                    rewritten[parameter][index] if parameter in rewritten else sp.Add(*terms)
                    for parameter, terms in groups.items()
                )
            )
            for index, groups in enumerate(by_parameter)
        ]
        entries = self._collected([self._logs(entry) for entry in entries])
        # `2 (J - 1)` stays a multiple of `J - 1`, which is there already.
        with distribute(False):
            self._factor_definitions()
            return tuple(self._spelled(self._factored(entry)) for entry in entries)

    # ------------------------------------------------------------------ names

    def _named(self, expression):
        """`expression` with a name for every sum in it that is a polynomial of the gradient.

        A sum with integration-point data in it is one too: what that data is at rest is not known
        here, so its terms must not be taken apart.
        """
        if not expression.args:
            return expression
        expression = expression.func(*(self._named(argument) for argument in expression.args))
        changing = [symbol for symbol in expression.free_symbols if symbol in self.rest]
        others = [symbol for symbol in expression.free_symbols if symbol not in self.rest]
        if (
            not expression.is_Add
            or not changing
            or (others and not any(is_quadrature_symbol(symbol) for symbol in others))
            or not expression.is_polynomial(*changing)
        ):
            return expression
        number, body = expression.primitive()
        if body.could_extract_minus_sign():
            number, body = -number, -body
        if body not in self.name_of:
            name = sp.Symbol("_sum%d" % len(self.name_of))
            self.name_of[body] = name
            self.rest[name] = sp.expand(self._at_rest(body))
            self.definition[name] = self._increment(body) if self._cancels(body.args) else body
        return number * self.name_of[body]

    def _restate_sums_of_sums(self):
        """The sums that others read, as their value at rest plus their increment in all of these.

        `C = 1 + 2 E` and `tr C = 3 + 2 tr E`: the constants cancel in every entry, not only where
        digits are lost.
        """
        sums = {
            name: body
            for name, body in self.definition.items()
            if not self._is_component(name) and self.rest[name].is_number
        }
        for name, body in sums.items():
            self.definition[name] = _in_terms_of(body, {n: b for n, b in sums.items() if n != name})
        read = {s for name in sums for s in self.definition[name].free_symbols if s in sums}
        restated = {
            name: self.rest[name] + self._increment_name(name)
            for name in sorted(read, key=str)
            if self.rest[name] != 0
        }
        for name in restated:
            # The increment of a trace is the sum of the other increments.
            if self.definition[name].free_symbols <= read:
                restated[name] = self.definition[name].xreplace(restated)
        for name in sums:
            if self.definition[name].free_symbols & restated.keys():
                self.definition[name] = sp.expand(self.definition[name].xreplace(restated))

    def _is_component(self, symbol):
        """Of the displacement gradient or of the deformation gradient."""
        return all(
            term.is_number or term in self.gradient
            for term in sp.Add.make_args(self.definition.get(symbol, symbol))
        )

    def _spelled(self, expression):
        """The names replaced by what they stand for."""
        while True:
            names = [symbol for symbol in expression.free_symbols if symbol in self.definition]
            if not names:
                return expression
            expression = expression.xreplace({name: self.definition[name] for name in names})

    def _at_rest(self, expression):
        return expression.xreplace(self.rest)

    def _changes(self, expression):
        return any(symbol in self.rest for symbol in expression.free_symbols)

    def _parameters(self, term):
        return sp.Mul(
            *(
                factor
                for factor in sp.Mul.make_args(term)
                if not (factor.is_number or self._changes(factor))
            )
        )

    def _cancels(self, terms):
        values = [self._at_rest(term) for term in terms]
        return any(value != 0 for value in values) and sp.expand(sp.Add(*values)) == 0

    def _read_by_every_entry(self, entries):
        """The names all entries read, but for the components of the deformation gradient."""
        reads = [frozenset().union(*(term.free_symbols for term in terms)) for terms in entries]
        return frozenset(
            symbol
            for symbol in frozenset.intersection(*reads)
            if not self._is_component(symbol)
        )

    # ------------------------------------------------------------- increments

    def _increments_of_groups(self, groups):
        common = self._common_root([term for terms in groups for term in terms])
        entries = []
        for terms in groups:
            terms = [term / common for term in terms]
            increment = self._increment(sp.Add(*terms))
            # Zero where the terms cancel; the stress at rest of an entry whose terms do not.
            rest = sp.expand(sp.Add(*(self._at_rest(term) for term in terms)))
            entries.append(common * (increment + rest))
        return entries

    def _common_root(self, terms):
        """`J**(-2/3)` of `J**(-2/3)` and `J**(-5/3)`: the roots stay outside of the increments."""
        roots = {}
        for term in terms:
            for base, exponent in term.as_powers_dict().items():
                if self._changes(base) and not exponent.is_Integer:
                    roots.setdefault(base, []).append(exponent)
        for exponents in roots.values():
            if len(exponents) != len(terms) or any(not (e - exponents[0]).is_Integer for e in exponents):
                raise _NoIncrement
        return sp.Mul(*(base ** max(exponents) for base, exponents in roots.items()))

    def _increment(self, expression):
        return sp.Add(*(self._term_increment(term) for term in _products(expression)))

    def _term_increment(self, term):
        constant, over, factors = sp.S.One, [], []
        for base, exponent in term.as_powers_dict().items():
            if not self._changes(base):
                constant *= base**exponent
            elif base not in self.rest or not exponent.is_Integer:
                raise _NoIncrement
            else:
                (over if exponent < 0 else factors).append((base, int(abs(exponent))))
        if not (over or factors):
            return sp.S.Zero
        # The longest sums first: only their increments are read, not the sums themselves.
        factors.sort(key=lambda factor: (-sp.count_ops(self._spelled(factor[0])), str(factor[0])))
        shared = [self._power(*factor) for factor in factors if factor[0] in self.shared]
        own = [self._power(*factor) for factor in factors if factor[0] not in self.shared]
        return constant * self._product_increment(self._quotient(shared, over) + own)

    def _power(self, base, exponent):
        """`(value, value at rest, increment)` of a power."""
        rest = self.rest[base]
        if rest == 0:
            return base**exponent, sp.S.Zero, base**exponent
        step = self._increment_name(base)
        return (
            base**exponent,
            rest**exponent,
            step
            * sp.Add(
                *(sp.binomial(exponent, k) * rest**k * step ** (exponent - 1 - k) for k in range(exponent))
            ),
        )

    def _increment_name(self, name):
        if name not in self.increments:
            step = sp.Symbol("_step%s" % name)
            self.increments[name] = step
            self.rest[step] = sp.S.Zero
            self.definition[step] = self._increment(self.definition[name])
        return self.increments[name]

    def _quotient(self, factors, over):
        """`factors` over the powers in `over`, as one factor."""
        if not over:
            return factors
        (divisor, exponent), *more = over
        if more or exponent != 1 or self.rest[divisor] == 0:
            raise _NoIncrement
        value = sp.Mul(*(factor[0] for factor in factors)) / divisor
        rest = sp.Mul(*(factor[1] for factor in factors)) / self.rest[divisor]
        step = self._product_increment(factors) - rest * self._increment_name(divisor)
        return [(value, rest, step / divisor)]

    @staticmethod
    def _product_increment(factors):
        terms, before = [], sp.S.One
        for index, (_, rest, step) in enumerate(factors):
            terms.append(before * step * sp.Mul(*(factor[0] for factor in factors[index + 1 :])))
            before *= rest
            if before == 0:
                break
        return sp.Add(*terms)

    def _logs(self, expression):
        """`log(J)` from the increment of `J`, which is there already."""
        return expression.replace(
            lambda node: node.func == sp.log and self.rest.get(node.args[0]) == 1,
            lambda node: sp.Function("sfem_log1p")(self._increment_name(node.args[0])),
        )

    # -------------------------------------------------------------- collecting

    def _collected(self, entries):
        """Each entry as a sum of (what all entries share) * (what is its own)."""
        entries = self._with_single_uses_inlined(entries)
        terms = [_products(entry) for entry in entries]
        shared = self._read_by_every_entry(terms)
        by_entry, numbers = [], {}
        for entry in terms:
            by_own = {}
            for term in entry:
                own = self._own_part(term, shared)
                by_own.setdefault(own, []).append(term / own)
            by_shared = {}
            for own, parts in by_own.items():
                number, factor = _number_and_rest(sp.Add(*parts))
                by_shared.setdefault(factor, []).append(number * own)
            by_entry.append(
                {factor: _number_and_rest(sp.Add(*own)) for factor, own in by_shared.items()}
            )
            for factor, (number, _) in by_entry[-1].items():
                numbers.setdefault(factor, set()).add(abs(number))
        # A number all entries have in front is part of what they share.
        named = {}
        for factor, found in numbers.items():
            number = found.pop() if len(found) == 1 else sp.S.One
            name = sp.Symbol("_shared%d" % len(self.factors))
            self.factors.append(name)
            self.definition[name] = sp.expand_mul(number * factor)
            named[factor] = name / number
        return [
            sp.Add(*(number * named[factor] * own for factor, (number, own) in entry.items()))
            for entry in by_entry
        ]

    def _factor_definitions(self):
        """The definitions in terms of each other -- `mu - p` next to `mu` and `p` -- and factored."""
        for names in (self.name_of.values(), self.increments.values(), self.factors):
            sums = {name: self.definition[name] for name in names if not self._is_component(name)}
            for name, body in sums.items():
                others = {n: b for n, b in sums.items() if n != name}
                self.definition[name] = self._factored(_in_terms_of(body, others))

    @staticmethod
    def _own_part(term, shared):
        return sp.Mul(*(f for f in sp.Mul.make_args(term) if not f.free_symbols <= shared))

    def _with_single_uses_inlined(self, entries):
        """A name read by one term only is no saving, and hides terms that could be collected.

        Unless it is multiplied by something else of that entry: taking it apart would repeat that.
        """
        while True:
            terms = [_products(entry) for entry in entries]
            shared = self._read_by_every_entry(terms)
            uses = {}
            for term in (term for entry in terms for term in entry):
                for symbol in term.free_symbols:
                    uses.setdefault(symbol, []).append(self._own_part(term, shared))
            single = {
                symbol: self.definition[symbol]
                for symbol, own in uses.items()
                if own == [symbol] and symbol in self.definition
            }
            if not single:
                return entries
            entries = [entry.xreplace(single) for entry in entries]

    def _factored(self, expression):
        """A sum of products with the factor most of them have in front, and so on for the rest.

        Fractional powers stay whole: `J**(-4/3)` is more accurate than `J**(-2/3)` squared.
        """
        if expression.is_Mul:
            return sp.Mul(*(self._factored(factor) for factor in expression.args))
        if not expression.is_Add:
            return expression
        number = _common_number(expression)
        terms = [term / number for term in expression.args]
        uses = {}
        for term in terms:
            for factor in sp.Mul.make_args(term):
                if not factor.is_number:
                    base, exponent = factor.as_base_exp()
                    whole = exponent if exponent.is_Integer else sp.ceiling(exponent)
                    if whole != 0:
                        uses.setdefault(sp.Pow(base, sp.sign(whole)), []).append(term)
                    if whole != exponent:
                        uses.setdefault(sp.Pow(base, exponent - whole), []).append(term)
        uses = {factor: having for factor, having in uses.items() if len(having) > 1}
        if not uses:
            return sp.Mul(number, sp.Add(*(self._factored(term) for term in terms)))
        # Of two as frequent a sum, not a parameter: what is left are parameters, the same for others.
        factor = max(
            uses, key=lambda f: (len(uses[f]), f in self.definition, self._changes(f), str(f))
        )
        inner = self._factored(sp.Add(*(term / factor for term in uses[factor])))
        others = [term for term in terms if term not in uses[factor]]
        rest = self._factored(sp.Add(*others))
        return sp.Mul(number, sp.Add(sp.Mul(factor, inner), rest))


def _common_number(expression):
    """What the numbers of a sum have in common, without making a fraction of any of them."""
    numbers = [term.as_coeff_Mul()[0] for term in expression.args]
    common = sp.gcd_list(numbers) if all(number.is_Integer for number in numbers) else sp.S.One
    if len({abs(number) for number in numbers}) == 1:
        common = abs(numbers[0])
    return -common if expression.could_extract_minus_sign() else common


def _in_terms_of(expression, sums):
    """`expression` with the name of any of `sums` that it contains, or contains a multiple of."""
    left = expression.as_coefficients_dict()
    found = sp.S.Zero
    for name, body in sorted(sums.items(), key=lambda item: -len(item[1].args)):
        terms = body.as_coefficients_dict()
        if not 1 < len(terms) < len(expression.args):
            continue
        multiples = {left[term] / number if term in left else None for term, number in terms.items()}
        if len(multiples) == 1 and None not in multiples:
            multiple = multiples.pop()
            found += multiple * name
            left = {term: number for term, number in left.items() if term not in terms}
    return found + sp.Add(*(number * term for term, number in left.items()))


def _number_and_rest(expression):
    number, rest = expression.primitive() if expression.is_Add else expression.as_coeff_Mul()
    return (-number, -rest) if rest.could_extract_minus_sign() else (number, rest)
