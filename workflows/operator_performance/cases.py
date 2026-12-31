#!/usr/bin/env python3
"""The runs of the operators' benchmark: one line of environment settings of `bench_operators` per run.

    cases.py host|device

Every element at a size that fills a socket of a Grace or a GH200's GPU, in standard and packed layout where the
host has both, with affine and with isoparametric geometry where the element tells them apart.
"""

import sys

#: Elements per side, of a scalar field and of a displacement: 4 to 13 million unknowns.
RESOLUTION = {
    "TRI3": (2048, 1448),
    "TRI6": (1024, 724),
    "QUAD4": (2048, 1448),
    "TET4": (160, 120),
    "TET10": (80, 60),
    "HEX8": (160, 120),
    "HEX27": (64, 48),
    "HEX64": (40, 32),
}
PLANE = ("TRI3", "TRI6", "QUAD4")
LEVELS = {"QUAD4": (1, 2, 4, 8), "TET4": (1, 2, 4, 8), "HEX8": (1, 2, 4, 8)}

ELASTIC = "{mu=1,lmbda=3}"
FUNCTIONS = "value+value_steps+gradient+apply+diag"
#: The operator, whether its field is a scalar, whether it is linear, and what is measured of it.
OPERATORS = (
    ("Laplace", True, True, FUNCTIONS + "+crs"),
    ("LinearElasticity" + ELASTIC, False, True, FUNCTIONS + "+block_diag+bsr"),
    ("NeoHookeanOgden" + ELASTIC, False, False, FUNCTIONS + "+block_diag+bsr+bsr_psd"),
)
#: The hexahedra of higher order: of vectors only, isoparametric.
HIGH_ORDER = {
    "HEX27": ("LinearElasticity" + ELASTIC, "NeoHookeanOgden" + ELASTIC),
    "HEX64": ("SaintVenantKirchhoff" + ELASTIC,),
}
OF_VECTORS = "value+value_steps+gradient+apply"
#: The stored tangents of the operator that is not linear, on the elements that have them.
STORED = "".join(
    "+stored_update_%s+stored_apply_%s" % (stored, stored)
    for stored in ("points_f32", "points_f16", "points_i8md", "element_matrix_f16", "bsr_f32", "bsr_f16", "bsr_i8")
)


def geometries(element, space):
    if element in ("TRI6", "QUAD4"):
        return ("isoparametric",)
    return ("affine", "isoparametric") if element in ("HEX8", "TET10") else ("affine",)


def high_order_cases(space):
    for element, operators in HIGH_ORDER.items():
        for operator in operators:
            projected = "" if operator.startswith("LinearElasticity") else "+bsr_psd"
            yield {
                "SFEM_ELEM_TYPE": element,
                "SFEM_BASE_RESOLUTION": RESOLUTION[element][1],
                "SFEM_ELEMENT_REFINE_LEVEL": 0,
                "SFEM_BLOCK_SIZE": 3,
                "SFEM_BENCH_GEOMETRY": "isoparametric",
                "SFEM_BENCH_LAYOUT": "standard",
                "SFEM_EXECUTION_SPACE": space,
                "SFEM_OPS": "%s:%s" % (operator, FUNCTIONS + "+block_diag+bsr" + projected),
            }


def cases(space):
    yield from high_order_cases(space)
    layouts = ("standard", "packed", "packed_two_pass") if space == "host" else ("standard",)
    for element, sizes in RESOLUTION.items():
        if element in HIGH_ORDER:
            continue
        for level in LEVELS.get(element, (1,)):
            for geometry in geometries(element, space):
                for layout in layouts if level == 1 and element not in PLANE else ("standard",):  # no packed kernels in 2D
                    for operator, scalar, linear, functions in OPERATORS:
                        if space == "device" and level > 1 and not (linear and geometry == "affine"):
                            functions = functions.replace("+crs", "").replace("+bsr_psd", "").replace("+bsr", "")  # no matrices of those
                        functions = functions if layout == "standard" else OF_VECTORS
                        if not linear and element not in PLANE:
                            functions += STORED
                        yield {
                            "SFEM_ELEM_TYPE": element,
                            "SFEM_BASE_RESOLUTION": sizes[not scalar] // level,
                            "SFEM_ELEMENT_REFINE_LEVEL": level if level > 1 else 0,
                            "SFEM_BLOCK_SIZE": 1 if scalar else 2 if element in PLANE else 3,
                            "SFEM_BENCH_GEOMETRY": geometry,
                            "SFEM_BENCH_LAYOUT": layout,
                            "SFEM_EXECUTION_SPACE": space,
                            "SFEM_OPS": "%s:%s" % (operator, functions),
                        }


if __name__ == "__main__":
    if sys.argv[1:] not in (["host"], ["device"]):
        sys.exit(__doc__)
    for case in cases(sys.argv[1]):
        print(";".join("%s=%s" % item for item in case.items()))
