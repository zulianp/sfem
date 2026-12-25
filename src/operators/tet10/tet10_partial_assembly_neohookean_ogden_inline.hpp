#ifndef SFEM_TET10_PARTIAL_ASSEMBLY_NEOHOOKEAN_OGDEN_INLINE_H
#define SFEM_TET10_PARTIAL_ASSEMBLY_NEOHOOKEAN_OGDEN_INLINE_H

#include "neohookean_ogden_S_ikmn.hpp"
#include "sfem_macros.hpp"

static SFEM_INLINE void tet10_F(const scalar_t *const SFEM_RESTRICT adjugate,
                                const scalar_t                      jacobian_determinant,
                                const scalar_t                      qx,
                                const scalar_t                      qy,
                                const scalar_t                      qz,
                                const scalar_t *const SFEM_RESTRICT dispx,
                                const scalar_t *const SFEM_RESTRICT dispy,
                                const scalar_t *const SFEM_RESTRICT dispz,
                                scalar_t *const SFEM_RESTRICT       F) {
    // mundane ops: 206 divs: 1 sqrts: 0
    // total ops: 214
    const scalar_t x0  = 1.0 / jacobian_determinant;
    const scalar_t x1  = 4 * qx;
    const scalar_t x2  = x1 - 1;
    const scalar_t x3  = 4 * qy;
    const scalar_t x4  = -dispx[6] * x3;
    const scalar_t x5  = qz - 1;
    const scalar_t x6  = 8 * qx + 4 * qy + 4 * x5;
    const scalar_t x7  = 4 * qz;
    const scalar_t x8  = x1 + x3 + x7 - 3;
    const scalar_t x9  = dispx[0] * x8;
    const scalar_t x10 = -dispx[7] * x7 + x9;
    const scalar_t x11 = dispx[1] * x2 - dispx[4] * x6 + dispx[5] * x3 + dispx[8] * x7 + x10 + x4;
    const scalar_t x12 = x3 - 1;
    const scalar_t x13 = -dispx[4] * x1;
    const scalar_t x14 = 4 * qx + 8 * qy + 4 * x5;
    const scalar_t x15 = dispx[2] * x12 + dispx[5] * x1 - dispx[6] * x14 + dispx[9] * x7 + x10 + x13;
    const scalar_t x16 = x7 - 1;
    const scalar_t x17 = 4 * qx + 4 * qy + 8 * qz - 4;
    const scalar_t x18 = dispx[3] * x16 - dispx[7] * x17 + dispx[8] * x1 + dispx[9] * x3 + x13 + x4 + x9;
    const scalar_t x19 = -dispy[6] * x3;
    const scalar_t x20 = dispy[0] * x8;
    const scalar_t x21 = -dispy[7] * x7 + x20;
    const scalar_t x22 = dispy[1] * x2 - dispy[4] * x6 + dispy[5] * x3 + dispy[8] * x7 + x19 + x21;
    const scalar_t x23 = -dispy[4] * x1;
    const scalar_t x24 = dispy[2] * x12 + dispy[5] * x1 - dispy[6] * x14 + dispy[9] * x7 + x21 + x23;
    const scalar_t x25 = dispy[3] * x16 - dispy[7] * x17 + dispy[8] * x1 + dispy[9] * x3 + x19 + x20 + x23;
    const scalar_t x26 = -dispz[6] * x3;
    const scalar_t x27 = dispz[0] * x8;
    const scalar_t x28 = -dispz[7] * x7 + x27;
    const scalar_t x29 = dispz[1] * x2 - dispz[4] * x6 + dispz[5] * x3 + dispz[8] * x7 + x26 + x28;
    const scalar_t x30 = -dispz[4] * x1;
    const scalar_t x31 = dispz[2] * x12 + dispz[5] * x1 - dispz[6] * x14 + dispz[9] * x7 + x28 + x30;
    const scalar_t x32 = dispz[3] * x16 - dispz[7] * x17 + dispz[8] * x1 + dispz[9] * x3 + x26 + x27 + x30;
    F[0]               = adjugate[0] * x0 * x11 + adjugate[3] * x0 * x15 + adjugate[6] * x0 * x18 + 1;
    F[1]               = x0 * (adjugate[1] * x11 + adjugate[4] * x15 + adjugate[7] * x18);
    F[2]               = x0 * (adjugate[2] * x11 + adjugate[5] * x15 + adjugate[8] * x18);
    F[3]               = x0 * (adjugate[0] * x22 + adjugate[3] * x24 + adjugate[6] * x25);
    F[4]               = adjugate[1] * x0 * x22 + adjugate[4] * x0 * x24 + adjugate[7] * x0 * x25 + 1;
    F[5]               = x0 * (adjugate[2] * x22 + adjugate[5] * x24 + adjugate[8] * x25);
    F[6]               = x0 * (adjugate[0] * x29 + adjugate[3] * x31 + adjugate[6] * x32);
    F[7]               = x0 * (adjugate[1] * x29 + adjugate[4] * x31 + adjugate[7] * x32);
    F[8]               = adjugate[2] * x0 * x29 + adjugate[5] * x0 * x31 + adjugate[8] * x0 * x32 + 1;
}

static SFEM_INLINE void tet10_Wimpn_compressed(scalar_t *const SFEM_RESTRICT Wimpn_compressed) {
    // mundane ops: 0 divs: 0 sqrts: 0
    // total ops: 0
    Wimpn_compressed[0] = 3.0 / 5.0;
    Wimpn_compressed[1] = 1.0 / 5.0;
    Wimpn_compressed[2] = 0;
    Wimpn_compressed[3] = -4.0 / 5.0;
    Wimpn_compressed[4] = -1.0 / 5.0;
    Wimpn_compressed[5] = -3.0 / 5.0;
    Wimpn_compressed[6] = 8.0 / 5.0;
    Wimpn_compressed[7] = 4.0 / 5.0;
    Wimpn_compressed[8] = -8.0 / 5.0;
}

static SFEM_INLINE void tet10_SdotHdotG(const scalar_t *const SFEM_RESTRICT S_ikmn_canonical,
                                        const scalar_t *const SFEM_RESTRICT Wimpn_compressed,
                                        const scalar_t *const SFEM_RESTRICT incx,
                                        const scalar_t *const SFEM_RESTRICT incy,
                                        const scalar_t *const SFEM_RESTRICT incz,
                                        scalar_t *const SFEM_RESTRICT       outx,
                                        scalar_t *const SFEM_RESTRICT       outy,
                                        scalar_t *const SFEM_RESTRICT       outz) {
    // mundane ops: 2060 divs: 0 sqrts: 0
    // total ops: 2060
    const scalar_t x0   = Wimpn_compressed[1] * incx[1];
    const scalar_t x1   = Wimpn_compressed[0] * incx[0];
    const scalar_t x2   = Wimpn_compressed[1] * incx[5] + Wimpn_compressed[4] * incx[7] + x1;
    const scalar_t x3   = Wimpn_compressed[1] * incx[8] + Wimpn_compressed[4] * incx[6];
    const scalar_t x4   = Wimpn_compressed[2] * incx[3];
    const scalar_t x5   = Wimpn_compressed[3] * incx[4];
    const scalar_t x6   = x4 + x5;
    const scalar_t x7   = Wimpn_compressed[2] * incx[2];
    const scalar_t x8   = Wimpn_compressed[2] * incx[9];
    const scalar_t x9   = x7 + x8;
    const scalar_t x10  = x6 + x9;
    const scalar_t x11  = x0 + x10 + x2 + x3;
    const scalar_t x12  = Wimpn_compressed[1] * incy[2];
    const scalar_t x13  = Wimpn_compressed[0] * incy[0];
    const scalar_t x14  = Wimpn_compressed[1] * incy[9] + Wimpn_compressed[4] * incy[4] + x13;
    const scalar_t x15  = Wimpn_compressed[1] * incy[5] + Wimpn_compressed[4] * incy[7];
    const scalar_t x16  = Wimpn_compressed[3] * incy[6];
    const scalar_t x17  = Wimpn_compressed[2] * incy[8];
    const scalar_t x18  = Wimpn_compressed[2] * incy[1];
    const scalar_t x19  = Wimpn_compressed[2] * incy[3];
    const scalar_t x20  = x18 + x19;
    const scalar_t x21  = x17 + x20;
    const scalar_t x22  = x16 + x21;
    const scalar_t x23  = x12 + x14 + x15 + x22;
    const scalar_t x24  = Wimpn_compressed[1] * incy[3];
    const scalar_t x25  = Wimpn_compressed[1] * incy[8] + Wimpn_compressed[4] * incy[6];
    const scalar_t x26  = Wimpn_compressed[3] * incy[7];
    const scalar_t x27  = Wimpn_compressed[2] * incy[2];
    const scalar_t x28  = Wimpn_compressed[2] * incy[5];
    const scalar_t x29  = x27 + x28;
    const scalar_t x30  = x18 + x29;
    const scalar_t x31  = x26 + x30;
    const scalar_t x32  = x14 + x24 + x25 + x31;
    const scalar_t x33  = Wimpn_compressed[1] * incz[1];
    const scalar_t x34  = Wimpn_compressed[0] * incz[0];
    const scalar_t x35  = Wimpn_compressed[1] * incz[5] + Wimpn_compressed[4] * incz[7] + x34;
    const scalar_t x36  = Wimpn_compressed[1] * incz[8] + Wimpn_compressed[4] * incz[6];
    const scalar_t x37  = Wimpn_compressed[2] * incz[3];
    const scalar_t x38  = Wimpn_compressed[3] * incz[4];
    const scalar_t x39  = x37 + x38;
    const scalar_t x40  = Wimpn_compressed[2] * incz[2];
    const scalar_t x41  = Wimpn_compressed[2] * incz[9];
    const scalar_t x42  = x40 + x41;
    const scalar_t x43  = x39 + x42;
    const scalar_t x44  = x33 + x35 + x36 + x43;
    const scalar_t x45  = Wimpn_compressed[1] * incz[2];
    const scalar_t x46  = Wimpn_compressed[1] * incz[9] + Wimpn_compressed[4] * incz[4];
    const scalar_t x47  = Wimpn_compressed[2] * incz[8];
    const scalar_t x48  = x37 + x47;
    const scalar_t x49  = Wimpn_compressed[2] * incz[1];
    const scalar_t x50  = Wimpn_compressed[3] * incz[6];
    const scalar_t x51  = x49 + x50;
    const scalar_t x52  = x48 + x51;
    const scalar_t x53  = x35 + x45 + x46 + x52;
    const scalar_t x54  = Wimpn_compressed[1] * incx[2];
    const scalar_t x55  = Wimpn_compressed[1] * incx[9] + Wimpn_compressed[4] * incx[4];
    const scalar_t x56  = Wimpn_compressed[2] * incx[8];
    const scalar_t x57  = x4 + x56;
    const scalar_t x58  = Wimpn_compressed[2] * incx[1];
    const scalar_t x59  = Wimpn_compressed[3] * incx[6];
    const scalar_t x60  = x58 + x59;
    const scalar_t x61  = x57 + x60;
    const scalar_t x62  = x2 + x54 + x55 + x61;
    const scalar_t x63  = Wimpn_compressed[1] * incz[3];
    const scalar_t x64  = Wimpn_compressed[3] * incz[7];
    const scalar_t x65  = Wimpn_compressed[2] * incz[5];
    const scalar_t x66  = x49 + x65;
    const scalar_t x67  = x40 + x66;
    const scalar_t x68  = x64 + x67;
    const scalar_t x69  = x34 + x36 + x46 + x63 + x68;
    const scalar_t x70  = Wimpn_compressed[1] * incx[3];
    const scalar_t x71  = Wimpn_compressed[3] * incx[7];
    const scalar_t x72  = Wimpn_compressed[2] * incx[5];
    const scalar_t x73  = x58 + x72;
    const scalar_t x74  = x7 + x73;
    const scalar_t x75  = x71 + x74;
    const scalar_t x76  = x1 + x3 + x55 + x70 + x75;
    const scalar_t x77  = Wimpn_compressed[1] * incy[1];
    const scalar_t x78  = Wimpn_compressed[3] * incy[4];
    const scalar_t x79  = Wimpn_compressed[2] * incy[9];
    const scalar_t x80  = x19 + x79;
    const scalar_t x81  = x27 + x80;
    const scalar_t x82  = x78 + x81;
    const scalar_t x83  = x13 + x15 + x25 + x77 + x82;
    const scalar_t x84  = Wimpn_compressed[4] * incx[8];
    const scalar_t x85  = Wimpn_compressed[1] * incx[0];
    const scalar_t x86  = Wimpn_compressed[1] * incx[7] + x85;
    const scalar_t x87  = x84 + x86;
    const scalar_t x88  = Wimpn_compressed[1] * incx[6];
    const scalar_t x89  = Wimpn_compressed[4] * incx[5];
    const scalar_t x90  = x88 + x89;
    const scalar_t x91  = Wimpn_compressed[0] * incx[1] + x10;
    const scalar_t x92  = x87 + x90 + x91;
    const scalar_t x93  = Wimpn_compressed[4] * incy[9];
    const scalar_t x94  = Wimpn_compressed[5] * incy[4] + x93;
    const scalar_t x95  = Wimpn_compressed[1] * incy[0];
    const scalar_t x96  = Wimpn_compressed[1] * incy[6] + x95;
    const scalar_t x97  = Wimpn_compressed[0] * incy[8] + x96;
    const scalar_t x98  = Wimpn_compressed[2] * incy[7];
    const scalar_t x99  = x30 + x98;
    const scalar_t x100 = Wimpn_compressed[4] * incy[3] + x99;
    const scalar_t x101 = x100 + x94 + x97;
    const scalar_t x102 = Wimpn_compressed[4] * incz[8];
    const scalar_t x103 = Wimpn_compressed[1] * incz[0];
    const scalar_t x104 = Wimpn_compressed[1] * incz[7] + x103;
    const scalar_t x105 = x102 + x104;
    const scalar_t x106 = Wimpn_compressed[1] * incz[6];
    const scalar_t x107 = Wimpn_compressed[4] * incz[5];
    const scalar_t x108 = x106 + x107;
    const scalar_t x109 = Wimpn_compressed[0] * incz[1] + x43;
    const scalar_t x110 = x105 + x108 + x109;
    const scalar_t x111 = Wimpn_compressed[0] * incz[5];
    const scalar_t x112 = Wimpn_compressed[4] * incz[9];
    const scalar_t x113 = Wimpn_compressed[5] * incz[4] + x112;
    const scalar_t x114 = Wimpn_compressed[4] * incz[2];
    const scalar_t x115 = Wimpn_compressed[2] * incz[6];
    const scalar_t x116 = x115 + x48;
    const scalar_t x117 = x116 + x49;
    const scalar_t x118 = x114 + x117;
    const scalar_t x119 = x104 + x111 + x113 + x118;
    const scalar_t x120 = Wimpn_compressed[0] * incx[5];
    const scalar_t x121 = Wimpn_compressed[4] * incx[9];
    const scalar_t x122 = Wimpn_compressed[5] * incx[4] + x121;
    const scalar_t x123 = Wimpn_compressed[4] * incx[2];
    const scalar_t x124 = Wimpn_compressed[2] * incx[6];
    const scalar_t x125 = x124 + x57;
    const scalar_t x126 = x125 + x58;
    const scalar_t x127 = x123 + x126;
    const scalar_t x128 = x120 + x122 + x127 + x86;
    const scalar_t x129 = Wimpn_compressed[0] * incz[8] + x103;
    const scalar_t x130 = Wimpn_compressed[4] * incz[3];
    const scalar_t x131 = Wimpn_compressed[2] * incz[7];
    const scalar_t x132 = x131 + x67;
    const scalar_t x133 = x130 + x132;
    const scalar_t x134 = x106 + x113 + x129 + x133;
    const scalar_t x135 = Wimpn_compressed[0] * incx[8] + x85;
    const scalar_t x136 = Wimpn_compressed[4] * incx[3];
    const scalar_t x137 = Wimpn_compressed[2] * incx[7];
    const scalar_t x138 = x137 + x74;
    const scalar_t x139 = x136 + x138;
    const scalar_t x140 = x122 + x135 + x139 + x88;
    const scalar_t x141 = Wimpn_compressed[1] * incy[7];
    const scalar_t x142 = Wimpn_compressed[4] * incy[5];
    const scalar_t x143 = x141 + x142;
    const scalar_t x144 = Wimpn_compressed[4] * incy[8];
    const scalar_t x145 = x144 + x96;
    const scalar_t x146 = Wimpn_compressed[0] * incy[1] + x82;
    const scalar_t x147 = x143 + x145 + x146;
    const scalar_t x148 = Wimpn_compressed[0] * incy[5] + x141 + x95;
    const scalar_t x149 = Wimpn_compressed[2] * incy[6];
    const scalar_t x150 = x149 + x21;
    const scalar_t x151 = Wimpn_compressed[4] * incy[2] + x150;
    const scalar_t x152 = x148 + x151 + x94;
    const scalar_t x153 = Wimpn_compressed[2] *
                          (incx[0] + incx[1] + incx[2] + incx[3] + incx[4] + incx[5] + incx[6] + incx[7] + incx[8] + incx[9]);
    const scalar_t x154 = S_ikmn_canonical[4] * x153;
    const scalar_t x155 = S_ikmn_canonical[1] * x153;
    const scalar_t x156 = S_ikmn_canonical[2] * x153;
    const scalar_t x157 = x155 + x156;
    const scalar_t x158 = Wimpn_compressed[2] *
                          (incy[0] + incy[1] + incy[2] + incy[3] + incy[4] + incy[5] + incy[6] + incy[7] + incy[8] + incy[9]);
    const scalar_t x159 = Wimpn_compressed[2] *
                          (incz[0] + incz[1] + incz[2] + incz[3] + incz[4] + incz[5] + incz[6] + incz[7] + incz[8] + incz[9]);
    const scalar_t x160 = S_ikmn_canonical[11] * x158 + S_ikmn_canonical[14] * x158 + S_ikmn_canonical[17] * x159 +
                          S_ikmn_canonical[20] * x159 + S_ikmn_canonical[23] * x159 + S_ikmn_canonical[5] * x153 +
                          S_ikmn_canonical[8] * x158;
    const scalar_t x161 = S_ikmn_canonical[10] * x158 + S_ikmn_canonical[13] * x158 + S_ikmn_canonical[16] * x159 +
                          S_ikmn_canonical[19] * x159 + S_ikmn_canonical[22] * x159 + S_ikmn_canonical[3] * x153 +
                          S_ikmn_canonical[7] * x158;
    const scalar_t x162 = Wimpn_compressed[1] * incy[4];
    const scalar_t x163 = x162 + x95;
    const scalar_t x164 = Wimpn_compressed[0] * incy[2] + x22;
    const scalar_t x165 = x143 + x163 + x164 + x93;
    const scalar_t x166 = Wimpn_compressed[5] * incy[6] + x144;
    const scalar_t x167 = Wimpn_compressed[0] * incy[9] + x163;
    const scalar_t x168 = x100 + x166 + x167;
    const scalar_t x169 = Wimpn_compressed[5] * incz[6];
    const scalar_t x170 = Wimpn_compressed[2] * incz[4];
    const scalar_t x171 = x37 + x42;
    const scalar_t x172 = x170 + x171;
    const scalar_t x173 = Wimpn_compressed[4] * incz[1] + x172;
    const scalar_t x174 = x105 + x111 + x169 + x173;
    const scalar_t x175 = Wimpn_compressed[0] * incz[2];
    const scalar_t x176 = Wimpn_compressed[1] * incz[4];
    const scalar_t x177 = x107 + x176;
    const scalar_t x178 = x104 + x112 + x175 + x177 + x52;
    const scalar_t x179 = Wimpn_compressed[5] * incx[6];
    const scalar_t x180 = Wimpn_compressed[2] * incx[4];
    const scalar_t x181 = x4 + x9;
    const scalar_t x182 = x180 + x181;
    const scalar_t x183 = Wimpn_compressed[4] * incx[1] + x182;
    const scalar_t x184 = x120 + x179 + x183 + x87;
    const scalar_t x185 = Wimpn_compressed[0] * incz[9] + x103;
    const scalar_t x186 = x102 + x176;
    const scalar_t x187 = x133 + x169 + x185 + x186;
    const scalar_t x188 = Wimpn_compressed[0] * incx[2];
    const scalar_t x189 = Wimpn_compressed[1] * incx[4];
    const scalar_t x190 = x189 + x89;
    const scalar_t x191 = x121 + x188 + x190 + x61 + x86;
    const scalar_t x192 = Wimpn_compressed[0] * incx[9] + x85;
    const scalar_t x193 = x189 + x84;
    const scalar_t x194 = x139 + x179 + x192 + x193;
    const scalar_t x195 = Wimpn_compressed[2] * incy[4];
    const scalar_t x196 = x195 + x81;
    const scalar_t x197 = Wimpn_compressed[4] * incy[1] + x196;
    const scalar_t x198 = x148 + x166 + x197;
    const scalar_t x199 = x154 + x160;
    const scalar_t x200 = S_ikmn_canonical[0] * x153 + S_ikmn_canonical[12] * x158 + S_ikmn_canonical[15] * x159 +
                          S_ikmn_canonical[18] * x159 + S_ikmn_canonical[21] * x159 + S_ikmn_canonical[6] * x158 +
                          S_ikmn_canonical[9] * x158;
    const scalar_t x201 = Wimpn_compressed[5] * incy[7] + x142;
    const scalar_t x202 = x151 + x167 + x201;
    const scalar_t x203 = Wimpn_compressed[0] * incy[3] + x31;
    const scalar_t x204 = x145 + x162 + x203 + x93;
    const scalar_t x205 = Wimpn_compressed[5] * incz[7];
    const scalar_t x206 = x108 + x129 + x173 + x205;
    const scalar_t x207 = x118 + x177 + x185 + x205;
    const scalar_t x208 = Wimpn_compressed[0] * incz[3] + x103;
    const scalar_t x209 = x106 + x112 + x186 + x208 + x68;
    const scalar_t x210 = Wimpn_compressed[5] * incx[7];
    const scalar_t x211 = x135 + x183 + x210 + x90;
    const scalar_t x212 = x127 + x190 + x192 + x210;
    const scalar_t x213 = Wimpn_compressed[0] * incx[3] + x85;
    const scalar_t x214 = x121 + x193 + x213 + x75 + x88;
    const scalar_t x215 = x197 + x201 + x97;
    const scalar_t x216 = x154 + x161;
    const scalar_t x217 = Wimpn_compressed[6] * incx[4];
    const scalar_t x218 = x137 + x72;
    const scalar_t x219 = Wimpn_compressed[3] * incx[0];
    const scalar_t x220 = x219 + x9;
    const scalar_t x221 = Wimpn_compressed[3] * incx[1] + x125 + x217 + x218 + x220;
    const scalar_t x222 = Wimpn_compressed[3] * incy[9];
    const scalar_t x223 = Wimpn_compressed[6] * incy[4];
    const scalar_t x224 = x222 + x223;
    const scalar_t x225 = Wimpn_compressed[4] * incy[0];
    const scalar_t x226 = Wimpn_compressed[7] * incy[7];
    const scalar_t x227 = x225 + x226;
    const scalar_t x228 = Wimpn_compressed[8] * incy[5] + x227;
    const scalar_t x229 = x12 + x150;
    const scalar_t x230 = x224 + x228 + x229;
    const scalar_t x231 = Wimpn_compressed[3] * incy[8];
    const scalar_t x232 = Wimpn_compressed[7] * incy[4];
    const scalar_t x233 = x231 + x232;
    const scalar_t x234 = Wimpn_compressed[3] * incy[0];
    const scalar_t x235 = x234 + x79;
    const scalar_t x236 = x149 + x29;
    const scalar_t x237 = x20 + x226 + x233 + x235 + x236;
    const scalar_t x238 = x225 + x24 + x99;
    const scalar_t x239 = Wimpn_compressed[7] * incy[6];
    const scalar_t x240 = Wimpn_compressed[8] * incy[8] + x239;
    const scalar_t x241 = x224 + x238 + x240;
    const scalar_t x242 = Wimpn_compressed[6] * incz[4];
    const scalar_t x243 = x131 + x65;
    const scalar_t x244 = Wimpn_compressed[3] * incz[0];
    const scalar_t x245 = x244 + x42;
    const scalar_t x246 = Wimpn_compressed[3] * incz[1] + x116 + x242 + x243 + x245;
    const scalar_t x247 = Wimpn_compressed[3] * incz[5];
    const scalar_t x248 = Wimpn_compressed[7] * incz[4];
    const scalar_t x249 = Wimpn_compressed[7] * incz[6];
    const scalar_t x250 = x247 + x248 + x249;
    const scalar_t x251 = Wimpn_compressed[3] * incz[8];
    const scalar_t x252 = Wimpn_compressed[4] * incz[0];
    const scalar_t x253 = Wimpn_compressed[7] * incz[7];
    const scalar_t x254 = x252 + x253;
    const scalar_t x255 = x251 + x254;
    const scalar_t x256 = Wimpn_compressed[5] * incz[1] + x171 + x250 + x255;
    const scalar_t x257 = x131 + x48;
    const scalar_t x258 = x250 + x49;
    const scalar_t x259 = x245 + x257 + x258;
    const scalar_t x260 = Wimpn_compressed[8] * incz[5];
    const scalar_t x261 = Wimpn_compressed[3] * incz[9];
    const scalar_t x262 = x242 + x261;
    const scalar_t x263 = x117 + x45;
    const scalar_t x264 = x254 + x260 + x262 + x263;
    const scalar_t x265 = x137 + x57;
    const scalar_t x266 = Wimpn_compressed[7] * incx[4];
    const scalar_t x267 = Wimpn_compressed[3] * incx[5];
    const scalar_t x268 = Wimpn_compressed[7] * incx[6];
    const scalar_t x269 = x267 + x268;
    const scalar_t x270 = x266 + x269;
    const scalar_t x271 = x270 + x58;
    const scalar_t x272 = x220 + x265 + x271;
    const scalar_t x273 = S_ikmn_canonical[1] * x272;
    const scalar_t x274 = Wimpn_compressed[4] * incx[0];
    const scalar_t x275 = Wimpn_compressed[7] * incx[7];
    const scalar_t x276 = x274 + x275;
    const scalar_t x277 = Wimpn_compressed[3] * incx[8];
    const scalar_t x278 = x181 + x277;
    const scalar_t x279 = Wimpn_compressed[5] * incx[1] + x270 + x276 + x278;
    const scalar_t x280 = x244 + x66;
    const scalar_t x281 = x248 + x251;
    const scalar_t x282 = x115 + x171 + x253 + x280 + x281;
    const scalar_t x283 = x132 + x252 + x63;
    const scalar_t x284 = Wimpn_compressed[8] * incz[8] + x249;
    const scalar_t x285 = x262 + x283 + x284;
    const scalar_t x286 = x219 + x73;
    const scalar_t x287 = x124 + x266 + x275 + x278 + x286;
    const scalar_t x288 = S_ikmn_canonical[2] * x287;
    const scalar_t x289 = Wimpn_compressed[3] * incx[9];
    const scalar_t x290 = x217 + x289;
    const scalar_t x291 = Wimpn_compressed[8] * incx[5] + x276;
    const scalar_t x292 = x126 + x54;
    const scalar_t x293 = x290 + x291 + x292;
    const scalar_t x294 = Wimpn_compressed[8] * incx[8] + x274;
    const scalar_t x295 = x138 + x70;
    const scalar_t x296 = x268 + x290 + x294 + x295;
    const scalar_t x297 = Wimpn_compressed[3] * incy[1] + x17 + x223 + x234 + x236 + x80 + x98;
    const scalar_t x298 = Wimpn_compressed[3] * incy[5];
    const scalar_t x299 = x239 + x298;
    const scalar_t x300 = x227 + x299;
    const scalar_t x301 = Wimpn_compressed[5] * incy[1] + x233 + x300 + x81;
    const scalar_t x302 = x21 + x232;
    const scalar_t x303 = x235 + x98;
    const scalar_t x304 = x27 + x299 + x302 + x303;
    const scalar_t x305 = Wimpn_compressed[6] * incx[5];
    const scalar_t x306 = Wimpn_compressed[8] * incx[6];
    const scalar_t x307 = Wimpn_compressed[7] * incx[8];
    const scalar_t x308 = x71 + x85;
    const scalar_t x309 = x307 + x308;
    const scalar_t x310 = x183 + x305 + x306 + x309;
    const scalar_t x311 = Wimpn_compressed[7] * incy[9];
    const scalar_t x312 = Wimpn_compressed[8] * incy[4] + x311;
    const scalar_t x313 = x26 + x95;
    const scalar_t x314 = Wimpn_compressed[6] * incy[5] + x313;
    const scalar_t x315 = x151 + x312 + x314;
    const scalar_t x316 = x100 + x95;
    const scalar_t x317 = Wimpn_compressed[7] * incy[8];
    const scalar_t x318 = Wimpn_compressed[8] * incy[6] + x317;
    const scalar_t x319 = Wimpn_compressed[6] * incy[9] + x78;
    const scalar_t x320 = x316 + x318 + x319;
    const scalar_t x321 = Wimpn_compressed[6] * incy[8] + x16;
    const scalar_t x322 = x312 + x316 + x321;
    const scalar_t x323 = Wimpn_compressed[6] * incz[5];
    const scalar_t x324 = Wimpn_compressed[8] * incz[6];
    const scalar_t x325 = Wimpn_compressed[7] * incz[8];
    const scalar_t x326 = x103 + x64;
    const scalar_t x327 = x325 + x326;
    const scalar_t x328 = x173 + x323 + x324 + x327;
    const scalar_t x329 = Wimpn_compressed[7] * incz[5];
    const scalar_t x330 = x329 + x50;
    const scalar_t x331 = x109 + x327 + x330;
    const scalar_t x332 = Wimpn_compressed[7] * incz[9];
    const scalar_t x333 = x326 + x332;
    const scalar_t x334 = x329 + x39 + x47;
    const scalar_t x335 = x175 + x333 + x334 + x51;
    const scalar_t x336 = Wimpn_compressed[8] * incz[4];
    const scalar_t x337 = x118 + x323 + x333 + x336;
    const scalar_t x338 = Wimpn_compressed[7] * incx[5];
    const scalar_t x339 = x338 + x59;
    const scalar_t x340 = x309 + x339 + x91;
    const scalar_t x341 = Wimpn_compressed[7] * incx[9];
    const scalar_t x342 = x308 + x341;
    const scalar_t x343 = x338 + x56 + x6;
    const scalar_t x344 = x188 + x342 + x343 + x60;
    const scalar_t x345 = Wimpn_compressed[6] * incz[9] + x103;
    const scalar_t x346 = x325 + x38;
    const scalar_t x347 = x133 + x324 + x345 + x346;
    const scalar_t x348 = Wimpn_compressed[6] * incz[8] + x103;
    const scalar_t x349 = x332 + x40 + x51;
    const scalar_t x350 = x130 + x243 + x336 + x348 + x349;
    const scalar_t x351 = Wimpn_compressed[6] * incx[9] + x85;
    const scalar_t x352 = x307 + x5;
    const scalar_t x353 = x139 + x306 + x351 + x352;
    const scalar_t x354 = Wimpn_compressed[8] * incx[4];
    const scalar_t x355 = x127 + x305 + x342 + x354;
    const scalar_t x356 = Wimpn_compressed[6] * incx[8] + x85;
    const scalar_t x357 = x341 + x60 + x7;
    const scalar_t x358 = x136 + x218 + x354 + x356 + x357;
    const scalar_t x359 = x197 + x314 + x318;
    const scalar_t x360 = Wimpn_compressed[7] * incy[5];
    const scalar_t x361 = x313 + x360;
    const scalar_t x362 = x16 + x317;
    const scalar_t x363 = x146 + x361 + x362;
    const scalar_t x364 = x311 + x78;
    const scalar_t x365 = x164 + x361 + x364;
    const scalar_t x366 = Wimpn_compressed[6] * incx[6];
    const scalar_t x367 = x277 + x366;
    const scalar_t x368 = x0 + x182;
    const scalar_t x369 = x291 + x367 + x368;
    const scalar_t x370 = Wimpn_compressed[6] * incy[6];
    const scalar_t x371 = x195 + x21;
    const scalar_t x372 = Wimpn_compressed[3] * incy[2] + x28 + x303 + x370 + x371;
    const scalar_t x373 = Wimpn_compressed[5] * incy[2] + x222 + x300 + x302;
    const scalar_t x374 = Wimpn_compressed[8] * incy[9];
    const scalar_t x375 = x233 + x238 + x370 + x374;
    const scalar_t x376 = x222 + x239;
    const scalar_t x377 = x226 + x234 + x29 + x371 + x376;
    const scalar_t x378 = Wimpn_compressed[6] * incz[6];
    const scalar_t x379 = x172 + x33;
    const scalar_t x380 = x255 + x260 + x378 + x379;
    const scalar_t x381 = x261 + x48;
    const scalar_t x382 = Wimpn_compressed[5] * incz[2] + x254 + x258 + x381;
    const scalar_t x383 = Wimpn_compressed[3] * incz[2] + x170 + x257 + x280 + x378 + x41;
    const scalar_t x384 = x289 + x57;
    const scalar_t x385 = Wimpn_compressed[5] * incx[2] + x271 + x276 + x384;
    const scalar_t x386 = Wimpn_compressed[8] * incz[9];
    const scalar_t x387 = x281 + x283 + x378 + x386;
    const scalar_t x388 = x249 + x67;
    const scalar_t x389 = x170 + x244 + x253 + x381 + x388;
    const scalar_t x390 = Wimpn_compressed[8] * incx[9] + x266 + x274;
    const scalar_t x391 = x295 + x367 + x390;
    const scalar_t x392 = Wimpn_compressed[3] * incx[2] + x180 + x265 + x286 + x366 + x8;
    const scalar_t x393 = x268 + x74;
    const scalar_t x394 = x180 + x219 + x275 + x384 + x393;
    const scalar_t x395 = S_ikmn_canonical[4] * x394;
    const scalar_t x396 = x196 + x77;
    const scalar_t x397 = x228 + x231 + x370 + x396;
    const scalar_t x398 = Wimpn_compressed[6] * incx[7];
    const scalar_t x399 = x269 + x294 + x368 + x398;
    const scalar_t x400 = Wimpn_compressed[6] * incy[7];
    const scalar_t x401 = x225 + x298 + x400;
    const scalar_t x402 = x229 + x232 + x374 + x401;
    const scalar_t x403 = Wimpn_compressed[5] * incy[3] + x227 + x233 + x30 + x376;
    const scalar_t x404 = Wimpn_compressed[3] * incy[3] + x149 + x17 + x195 + x235 + x30 + x400;
    const scalar_t x405 = Wimpn_compressed[6] * incz[7];
    const scalar_t x406 = x247 + x252 + x405;
    const scalar_t x407 = x284 + x379 + x406;
    const scalar_t x408 = x248 + x263 + x386 + x406;
    const scalar_t x409 = x267 + x292 + x390 + x398;
    const scalar_t x410 = Wimpn_compressed[5] * incz[3] + x248 + x255 + x261 + x388;
    const scalar_t x411 = Wimpn_compressed[3] * incz[3] + x115 + x170 + x245 + x405 + x47 + x66;
    const scalar_t x412 = Wimpn_compressed[5] * incx[3] + x266 + x276 + x277 + x289 + x393;
    const scalar_t x413 = Wimpn_compressed[3] * incx[3] + x124 + x180 + x220 + x398 + x56 + x73;
    const scalar_t x414 = x240 + x396 + x401;
    const scalar_t x415 = Wimpn_compressed[8] * incx[7];
    const scalar_t x416 = x183 + x339 + x356 + x415;
    const scalar_t x417 = x203 + x362 + x364 + x95;
    const scalar_t x418 = Wimpn_compressed[8] * incz[7];
    const scalar_t x419 = x173 + x330 + x348 + x418;
    const scalar_t x420 = x114 + x115 + x334 + x345 + x418 + x49;
    const scalar_t x421 = x123 + x124 + x343 + x351 + x415 + x58;
    const scalar_t x422 = x208 + x346 + x349 + x64 + x65;
    const scalar_t x423 = x213 + x352 + x357 + x71 + x72;
    const scalar_t x424 = Wimpn_compressed[8] * incy[7] + x360 + x95;
    const scalar_t x425 = x197 + x321 + x424;
    const scalar_t x426 = x151 + x319 + x424;
    const scalar_t x427 = S_ikmn_canonical[28] * x158;
    const scalar_t x428 = S_ikmn_canonical[25] * x158;
    const scalar_t x429 = S_ikmn_canonical[26] * x158;
    const scalar_t x430 = x428 + x429;
    const scalar_t x431 = S_ikmn_canonical[12] * x153 + S_ikmn_canonical[13] * x153 + S_ikmn_canonical[14] * x153 +
                          S_ikmn_canonical[29] * x158 + S_ikmn_canonical[32] * x159 + S_ikmn_canonical[35] * x159 +
                          S_ikmn_canonical[38] * x159;
    const scalar_t x432 = S_ikmn_canonical[10] * x153 + S_ikmn_canonical[11] * x153 + S_ikmn_canonical[27] * x158 +
                          S_ikmn_canonical[31] * x159 + S_ikmn_canonical[34] * x159 + S_ikmn_canonical[37] * x159 +
                          S_ikmn_canonical[9] * x153;
    const scalar_t x433 = x427 + x431;
    const scalar_t x434 = S_ikmn_canonical[24] * x158 + S_ikmn_canonical[30] * x159 + S_ikmn_canonical[33] * x159 +
                          S_ikmn_canonical[36] * x159 + S_ikmn_canonical[6] * x153 + S_ikmn_canonical[7] * x153 +
                          S_ikmn_canonical[8] * x153;
    const scalar_t x435 = x427 + x432;
    const scalar_t x436 = S_ikmn_canonical[25] * x304;
    const scalar_t x437 = S_ikmn_canonical[26] * x237;
    const scalar_t x438 = S_ikmn_canonical[28] * x377;
    const scalar_t x439 = S_ikmn_canonical[43] * x159;
    const scalar_t x440 = S_ikmn_canonical[40] * x159;
    const scalar_t x441 = S_ikmn_canonical[41] * x159;
    const scalar_t x442 = x440 + x441;
    const scalar_t x443 = S_ikmn_canonical[21] * x153 + S_ikmn_canonical[22] * x153 + S_ikmn_canonical[23] * x153 +
                          S_ikmn_canonical[36] * x158 + S_ikmn_canonical[37] * x158 + S_ikmn_canonical[38] * x158 +
                          S_ikmn_canonical[44] * x159;
    const scalar_t x444 = S_ikmn_canonical[18] * x153 + S_ikmn_canonical[19] * x153 + S_ikmn_canonical[20] * x153 +
                          S_ikmn_canonical[33] * x158 + S_ikmn_canonical[34] * x158 + S_ikmn_canonical[35] * x158 +
                          S_ikmn_canonical[42] * x159;
    const scalar_t x445 = x439 + x443;
    const scalar_t x446 = S_ikmn_canonical[15] * x153 + S_ikmn_canonical[16] * x153 + S_ikmn_canonical[17] * x153 +
                          S_ikmn_canonical[30] * x158 + S_ikmn_canonical[31] * x158 + S_ikmn_canonical[32] * x158 +
                          S_ikmn_canonical[39] * x159;
    const scalar_t x447 = x439 + x444;
    const scalar_t x448 = S_ikmn_canonical[40] * x259;
    const scalar_t x449 = S_ikmn_canonical[41] * x282;
    const scalar_t x450 = S_ikmn_canonical[43] * x389;
    outx[0] = S_ikmn_canonical[0] * x11 + S_ikmn_canonical[10] * x23 + S_ikmn_canonical[11] * x23 + S_ikmn_canonical[12] * x32 +
              S_ikmn_canonical[13] * x32 + S_ikmn_canonical[14] * x32 + S_ikmn_canonical[15] * x44 + S_ikmn_canonical[16] * x44 +
              S_ikmn_canonical[17] * x44 + S_ikmn_canonical[18] * x53 + S_ikmn_canonical[19] * x53 + S_ikmn_canonical[1] * x11 +
              S_ikmn_canonical[1] * x62 + S_ikmn_canonical[20] * x53 + S_ikmn_canonical[21] * x69 + S_ikmn_canonical[22] * x69 +
              S_ikmn_canonical[23] * x69 + S_ikmn_canonical[2] * x11 + S_ikmn_canonical[2] * x76 + S_ikmn_canonical[3] * x62 +
              S_ikmn_canonical[4] * x62 + S_ikmn_canonical[4] * x76 + S_ikmn_canonical[5] * x76 + S_ikmn_canonical[6] * x83 +
              S_ikmn_canonical[7] * x83 + S_ikmn_canonical[8] * x83 + S_ikmn_canonical[9] * x23;
    outx[1] = S_ikmn_canonical[0] * x92 + S_ikmn_canonical[12] * x101 + S_ikmn_canonical[15] * x110 +
              S_ikmn_canonical[18] * x119 + S_ikmn_canonical[1] * x128 + S_ikmn_canonical[21] * x134 +
              S_ikmn_canonical[2] * x140 + S_ikmn_canonical[6] * x147 + S_ikmn_canonical[9] * x152 + 2 * x154 + x157 + x160 +
              x161;
    outx[2] = S_ikmn_canonical[10] * x165 + S_ikmn_canonical[13] * x168 + S_ikmn_canonical[16] * x174 +
              S_ikmn_canonical[19] * x178 + S_ikmn_canonical[1] * x184 + S_ikmn_canonical[22] * x187 +
              S_ikmn_canonical[3] * x191 + S_ikmn_canonical[4] * x194 + S_ikmn_canonical[7] * x198 + x155 + 2 * x156 + x199 +
              x200;
    outx[3] = S_ikmn_canonical[11] * x202 + S_ikmn_canonical[14] * x204 + S_ikmn_canonical[17] * x206 +
              S_ikmn_canonical[20] * x207 + S_ikmn_canonical[23] * x209 + S_ikmn_canonical[2] * x211 +
              S_ikmn_canonical[4] * x212 + S_ikmn_canonical[5] * x214 + S_ikmn_canonical[8] * x215 + 2 * x155 + x156 + x200 +
              x216;
    outx[4] = S_ikmn_canonical[0] * x221 + S_ikmn_canonical[10] * x230 + S_ikmn_canonical[11] * x230 +
              S_ikmn_canonical[12] * x237 + S_ikmn_canonical[13] * x241 + S_ikmn_canonical[14] * x241 +
              S_ikmn_canonical[15] * x246 + S_ikmn_canonical[16] * x256 + S_ikmn_canonical[17] * x256 +
              S_ikmn_canonical[18] * x259 + S_ikmn_canonical[19] * x264 + S_ikmn_canonical[1] * x279 +
              S_ikmn_canonical[20] * x264 + S_ikmn_canonical[21] * x282 + S_ikmn_canonical[22] * x285 +
              S_ikmn_canonical[23] * x285 + S_ikmn_canonical[2] * x279 + S_ikmn_canonical[3] * x293 + S_ikmn_canonical[4] * x293 +
              S_ikmn_canonical[4] * x296 + S_ikmn_canonical[5] * x296 + S_ikmn_canonical[6] * x297 + S_ikmn_canonical[7] * x301 +
              S_ikmn_canonical[8] * x301 + S_ikmn_canonical[9] * x304 + x273 + x288;
    outx[5] = S_ikmn_canonical[0] * x310 + S_ikmn_canonical[10] * x315 + S_ikmn_canonical[12] * x320 +
              S_ikmn_canonical[13] * x322 + S_ikmn_canonical[15] * x328 + S_ikmn_canonical[16] * x331 +
              S_ikmn_canonical[18] * x335 + S_ikmn_canonical[19] * x337 + S_ikmn_canonical[1] * x340 +
              S_ikmn_canonical[1] * x344 + S_ikmn_canonical[21] * x347 + S_ikmn_canonical[22] * x350 +
              S_ikmn_canonical[2] * x353 + S_ikmn_canonical[3] * x355 + S_ikmn_canonical[4] * x358 + S_ikmn_canonical[6] * x359 +
              S_ikmn_canonical[7] * x363 + S_ikmn_canonical[9] * x365 + x156 + x199;
    outx[6] = S_ikmn_canonical[0] * x369 + S_ikmn_canonical[10] * x372 + S_ikmn_canonical[11] * x373 +
              S_ikmn_canonical[12] * x375 + S_ikmn_canonical[13] * x377 + S_ikmn_canonical[14] * x375 +
              S_ikmn_canonical[15] * x380 + S_ikmn_canonical[16] * x259 + S_ikmn_canonical[17] * x380 +
              S_ikmn_canonical[18] * x382 + S_ikmn_canonical[19] * x383 + S_ikmn_canonical[1] * x385 +
              S_ikmn_canonical[20] * x382 + S_ikmn_canonical[21] * x387 + S_ikmn_canonical[22] * x389 +
              S_ikmn_canonical[23] * x387 + S_ikmn_canonical[2] * x369 + S_ikmn_canonical[2] * x391 + S_ikmn_canonical[3] * x392 +
              S_ikmn_canonical[4] * x385 + S_ikmn_canonical[5] * x391 + S_ikmn_canonical[6] * x397 + S_ikmn_canonical[7] * x304 +
              S_ikmn_canonical[8] * x397 + S_ikmn_canonical[9] * x373 + x273 + x395;
    outx[7] = S_ikmn_canonical[0] * x399 + S_ikmn_canonical[10] * x402 + S_ikmn_canonical[11] * x377 +
              S_ikmn_canonical[12] * x403 + S_ikmn_canonical[13] * x403 + S_ikmn_canonical[14] * x404 +
              S_ikmn_canonical[15] * x407 + S_ikmn_canonical[16] * x407 + S_ikmn_canonical[17] * x282 +
              S_ikmn_canonical[18] * x408 + S_ikmn_canonical[19] * x408 + S_ikmn_canonical[1] * x399 +
              S_ikmn_canonical[1] * x409 + S_ikmn_canonical[20] * x389 + S_ikmn_canonical[21] * x410 +
              S_ikmn_canonical[22] * x410 + S_ikmn_canonical[23] * x411 + S_ikmn_canonical[2] * x412 +
              S_ikmn_canonical[3] * x409 + S_ikmn_canonical[4] * x412 + S_ikmn_canonical[5] * x413 + S_ikmn_canonical[6] * x414 +
              S_ikmn_canonical[7] * x414 + S_ikmn_canonical[8] * x237 + S_ikmn_canonical[9] * x402 + x288 + x395;
    outx[8] = S_ikmn_canonical[0] * x416 + S_ikmn_canonical[11] * x315 + S_ikmn_canonical[12] * x417 +
              S_ikmn_canonical[14] * x322 + S_ikmn_canonical[15] * x419 + S_ikmn_canonical[17] * x331 +
              S_ikmn_canonical[18] * x420 + S_ikmn_canonical[1] * x421 + S_ikmn_canonical[20] * x337 +
              S_ikmn_canonical[21] * x422 + S_ikmn_canonical[23] * x350 + S_ikmn_canonical[2] * x340 +
              S_ikmn_canonical[2] * x423 + S_ikmn_canonical[4] * x355 + S_ikmn_canonical[5] * x358 + S_ikmn_canonical[6] * x425 +
              S_ikmn_canonical[8] * x363 + S_ikmn_canonical[9] * x426 + x155 + x216;
    outx[9] = S_ikmn_canonical[10] * x426 + S_ikmn_canonical[11] * x365 + S_ikmn_canonical[13] * x417 +
              S_ikmn_canonical[14] * x320 + S_ikmn_canonical[16] * x419 + S_ikmn_canonical[17] * x328 +
              S_ikmn_canonical[19] * x420 + S_ikmn_canonical[1] * x416 + S_ikmn_canonical[20] * x335 +
              S_ikmn_canonical[22] * x422 + S_ikmn_canonical[23] * x347 + S_ikmn_canonical[2] * x310 +
              S_ikmn_canonical[3] * x421 + S_ikmn_canonical[4] * x344 + S_ikmn_canonical[4] * x423 + S_ikmn_canonical[5] * x353 +
              S_ikmn_canonical[7] * x425 + S_ikmn_canonical[8] * x359 + x157 + x200;
    outy[0] = S_ikmn_canonical[10] * x62 + S_ikmn_canonical[11] * x76 + S_ikmn_canonical[12] * x11 + S_ikmn_canonical[13] * x62 +
              S_ikmn_canonical[14] * x76 + S_ikmn_canonical[24] * x83 + S_ikmn_canonical[25] * x23 + S_ikmn_canonical[25] * x83 +
              S_ikmn_canonical[26] * x32 + S_ikmn_canonical[26] * x83 + S_ikmn_canonical[27] * x23 + S_ikmn_canonical[28] * x23 +
              S_ikmn_canonical[28] * x32 + S_ikmn_canonical[29] * x32 + S_ikmn_canonical[30] * x44 + S_ikmn_canonical[31] * x44 +
              S_ikmn_canonical[32] * x44 + S_ikmn_canonical[33] * x53 + S_ikmn_canonical[34] * x53 + S_ikmn_canonical[35] * x53 +
              S_ikmn_canonical[36] * x69 + S_ikmn_canonical[37] * x69 + S_ikmn_canonical[38] * x69 + S_ikmn_canonical[6] * x11 +
              S_ikmn_canonical[7] * x62 + S_ikmn_canonical[8] * x76 + S_ikmn_canonical[9] * x11;
    outy[1] = S_ikmn_canonical[24] * x147 + S_ikmn_canonical[25] * x152 + S_ikmn_canonical[26] * x101 +
              S_ikmn_canonical[30] * x110 + S_ikmn_canonical[33] * x119 + S_ikmn_canonical[36] * x134 +
              S_ikmn_canonical[6] * x92 + S_ikmn_canonical[7] * x128 + S_ikmn_canonical[8] * x140 + 2 * x427 + x430 + x431 + x432;
    outy[2] = S_ikmn_canonical[10] * x191 + S_ikmn_canonical[11] * x194 + S_ikmn_canonical[25] * x198 +
              S_ikmn_canonical[27] * x165 + S_ikmn_canonical[28] * x168 + S_ikmn_canonical[31] * x174 +
              S_ikmn_canonical[34] * x178 + S_ikmn_canonical[37] * x187 + S_ikmn_canonical[9] * x184 + x428 + 2 * x429 + x433 +
              x434;
    outy[3] = S_ikmn_canonical[12] * x211 + S_ikmn_canonical[13] * x212 + S_ikmn_canonical[14] * x214 +
              S_ikmn_canonical[26] * x215 + S_ikmn_canonical[28] * x202 + S_ikmn_canonical[29] * x204 +
              S_ikmn_canonical[32] * x206 + S_ikmn_canonical[35] * x207 + S_ikmn_canonical[38] * x209 + 2 * x428 + x429 + x434 +
              x435;
    outy[4] = S_ikmn_canonical[10] * x293 + S_ikmn_canonical[11] * x296 + S_ikmn_canonical[12] * x279 +
              S_ikmn_canonical[13] * x293 + S_ikmn_canonical[14] * x296 + S_ikmn_canonical[24] * x297 +
              S_ikmn_canonical[25] * x301 + S_ikmn_canonical[26] * x301 + S_ikmn_canonical[27] * x230 +
              S_ikmn_canonical[28] * x230 + S_ikmn_canonical[28] * x241 + S_ikmn_canonical[29] * x241 +
              S_ikmn_canonical[30] * x246 + S_ikmn_canonical[31] * x256 + S_ikmn_canonical[32] * x256 +
              S_ikmn_canonical[33] * x259 + S_ikmn_canonical[34] * x264 + S_ikmn_canonical[35] * x264 +
              S_ikmn_canonical[36] * x282 + S_ikmn_canonical[37] * x285 + S_ikmn_canonical[38] * x285 +
              S_ikmn_canonical[6] * x221 + S_ikmn_canonical[7] * x272 + S_ikmn_canonical[8] * x287 + S_ikmn_canonical[9] * x279 +
              x436 + x437;
    outy[5] = S_ikmn_canonical[10] * x355 + S_ikmn_canonical[11] * x358 + S_ikmn_canonical[24] * x359 +
              S_ikmn_canonical[25] * x363 + S_ikmn_canonical[25] * x365 + S_ikmn_canonical[26] * x320 +
              S_ikmn_canonical[27] * x315 + S_ikmn_canonical[28] * x322 + S_ikmn_canonical[30] * x328 +
              S_ikmn_canonical[31] * x331 + S_ikmn_canonical[33] * x335 + S_ikmn_canonical[34] * x337 +
              S_ikmn_canonical[36] * x347 + S_ikmn_canonical[37] * x350 + S_ikmn_canonical[6] * x310 +
              S_ikmn_canonical[7] * x344 + S_ikmn_canonical[8] * x353 + S_ikmn_canonical[9] * x340 + x429 + x433;
    outy[6] = S_ikmn_canonical[10] * x392 + S_ikmn_canonical[11] * x394 + S_ikmn_canonical[12] * x369 +
              S_ikmn_canonical[13] * x385 + S_ikmn_canonical[14] * x391 + S_ikmn_canonical[24] * x397 +
              S_ikmn_canonical[25] * x373 + S_ikmn_canonical[26] * x375 + S_ikmn_canonical[26] * x397 +
              S_ikmn_canonical[27] * x372 + S_ikmn_canonical[28] * x373 + S_ikmn_canonical[29] * x375 +
              S_ikmn_canonical[30] * x380 + S_ikmn_canonical[31] * x259 + S_ikmn_canonical[32] * x380 +
              S_ikmn_canonical[33] * x382 + S_ikmn_canonical[34] * x383 + S_ikmn_canonical[35] * x382 +
              S_ikmn_canonical[36] * x387 + S_ikmn_canonical[37] * x389 + S_ikmn_canonical[38] * x387 +
              S_ikmn_canonical[6] * x369 + S_ikmn_canonical[7] * x385 + S_ikmn_canonical[8] * x391 + S_ikmn_canonical[9] * x272 +
              x436 + x438;
    outy[7] = S_ikmn_canonical[10] * x409 + S_ikmn_canonical[11] * x412 + S_ikmn_canonical[12] * x287 +
              S_ikmn_canonical[13] * x394 + S_ikmn_canonical[14] * x413 + S_ikmn_canonical[24] * x414 +
              S_ikmn_canonical[25] * x402 + S_ikmn_canonical[25] * x414 + S_ikmn_canonical[26] * x403 +
              S_ikmn_canonical[27] * x402 + S_ikmn_canonical[28] * x403 + S_ikmn_canonical[29] * x404 +
              S_ikmn_canonical[30] * x407 + S_ikmn_canonical[31] * x407 + S_ikmn_canonical[32] * x282 +
              S_ikmn_canonical[33] * x408 + S_ikmn_canonical[34] * x408 + S_ikmn_canonical[35] * x389 +
              S_ikmn_canonical[36] * x410 + S_ikmn_canonical[37] * x410 + S_ikmn_canonical[38] * x411 +
              S_ikmn_canonical[6] * x399 + S_ikmn_canonical[7] * x409 + S_ikmn_canonical[8] * x412 + S_ikmn_canonical[9] * x399 +
              x437 + x438;
    outy[8] = S_ikmn_canonical[12] * x340 + S_ikmn_canonical[13] * x355 + S_ikmn_canonical[14] * x358 +
              S_ikmn_canonical[24] * x425 + S_ikmn_canonical[25] * x426 + S_ikmn_canonical[26] * x363 +
              S_ikmn_canonical[26] * x417 + S_ikmn_canonical[28] * x315 + S_ikmn_canonical[29] * x322 +
              S_ikmn_canonical[30] * x419 + S_ikmn_canonical[32] * x331 + S_ikmn_canonical[33] * x420 +
              S_ikmn_canonical[35] * x337 + S_ikmn_canonical[36] * x422 + S_ikmn_canonical[38] * x350 +
              S_ikmn_canonical[6] * x416 + S_ikmn_canonical[7] * x421 + S_ikmn_canonical[8] * x423 + x428 + x435;
    outy[9] = S_ikmn_canonical[10] * x421 + S_ikmn_canonical[11] * x423 + S_ikmn_canonical[12] * x310 +
              S_ikmn_canonical[13] * x344 + S_ikmn_canonical[14] * x353 + S_ikmn_canonical[25] * x425 +
              S_ikmn_canonical[26] * x359 + S_ikmn_canonical[27] * x426 + S_ikmn_canonical[28] * x365 +
              S_ikmn_canonical[28] * x417 + S_ikmn_canonical[29] * x320 + S_ikmn_canonical[31] * x419 +
              S_ikmn_canonical[32] * x328 + S_ikmn_canonical[34] * x420 + S_ikmn_canonical[35] * x335 +
              S_ikmn_canonical[37] * x422 + S_ikmn_canonical[38] * x347 + S_ikmn_canonical[9] * x416 + x430 + x434;
    outz[0] = S_ikmn_canonical[15] * x11 + S_ikmn_canonical[16] * x62 + S_ikmn_canonical[17] * x76 + S_ikmn_canonical[18] * x11 +
              S_ikmn_canonical[19] * x62 + S_ikmn_canonical[20] * x76 + S_ikmn_canonical[21] * x11 + S_ikmn_canonical[22] * x62 +
              S_ikmn_canonical[23] * x76 + S_ikmn_canonical[30] * x83 + S_ikmn_canonical[31] * x23 + S_ikmn_canonical[32] * x32 +
              S_ikmn_canonical[33] * x83 + S_ikmn_canonical[34] * x23 + S_ikmn_canonical[35] * x32 + S_ikmn_canonical[36] * x83 +
              S_ikmn_canonical[37] * x23 + S_ikmn_canonical[38] * x32 + S_ikmn_canonical[39] * x44 + S_ikmn_canonical[40] * x44 +
              S_ikmn_canonical[40] * x53 + S_ikmn_canonical[41] * x44 + S_ikmn_canonical[41] * x69 + S_ikmn_canonical[42] * x53 +
              S_ikmn_canonical[43] * x53 + S_ikmn_canonical[43] * x69 + S_ikmn_canonical[44] * x69;
    outz[1] = S_ikmn_canonical[15] * x92 + S_ikmn_canonical[16] * x128 + S_ikmn_canonical[17] * x140 +
              S_ikmn_canonical[30] * x147 + S_ikmn_canonical[31] * x152 + S_ikmn_canonical[32] * x101 +
              S_ikmn_canonical[39] * x110 + S_ikmn_canonical[40] * x119 + S_ikmn_canonical[41] * x134 + 2 * x439 + x442 + x443 +
              x444;
    outz[2] = S_ikmn_canonical[18] * x184 + S_ikmn_canonical[19] * x191 + S_ikmn_canonical[20] * x194 +
              S_ikmn_canonical[33] * x198 + S_ikmn_canonical[34] * x165 + S_ikmn_canonical[35] * x168 +
              S_ikmn_canonical[40] * x174 + S_ikmn_canonical[42] * x178 + S_ikmn_canonical[43] * x187 + x440 + 2 * x441 + x445 +
              x446;
    outz[3] = S_ikmn_canonical[21] * x211 + S_ikmn_canonical[22] * x212 + S_ikmn_canonical[23] * x214 +
              S_ikmn_canonical[36] * x215 + S_ikmn_canonical[37] * x202 + S_ikmn_canonical[38] * x204 +
              S_ikmn_canonical[41] * x206 + S_ikmn_canonical[43] * x207 + S_ikmn_canonical[44] * x209 + 2 * x440 + x441 + x446 +
              x447;
    outz[4] = S_ikmn_canonical[15] * x221 + S_ikmn_canonical[16] * x272 + S_ikmn_canonical[17] * x287 +
              S_ikmn_canonical[18] * x279 + S_ikmn_canonical[19] * x293 + S_ikmn_canonical[20] * x296 +
              S_ikmn_canonical[21] * x279 + S_ikmn_canonical[22] * x293 + S_ikmn_canonical[23] * x296 +
              S_ikmn_canonical[30] * x297 + S_ikmn_canonical[31] * x304 + S_ikmn_canonical[32] * x237 +
              S_ikmn_canonical[33] * x301 + S_ikmn_canonical[34] * x230 + S_ikmn_canonical[35] * x241 +
              S_ikmn_canonical[36] * x301 + S_ikmn_canonical[37] * x230 + S_ikmn_canonical[38] * x241 +
              S_ikmn_canonical[39] * x246 + S_ikmn_canonical[40] * x256 + S_ikmn_canonical[41] * x256 +
              S_ikmn_canonical[42] * x264 + S_ikmn_canonical[43] * x264 + S_ikmn_canonical[43] * x285 +
              S_ikmn_canonical[44] * x285 + x448 + x449;
    outz[5] = S_ikmn_canonical[15] * x310 + S_ikmn_canonical[16] * x344 + S_ikmn_canonical[17] * x353 +
              S_ikmn_canonical[18] * x340 + S_ikmn_canonical[19] * x355 + S_ikmn_canonical[20] * x358 +
              S_ikmn_canonical[30] * x359 + S_ikmn_canonical[31] * x365 + S_ikmn_canonical[32] * x320 +
              S_ikmn_canonical[33] * x363 + S_ikmn_canonical[34] * x315 + S_ikmn_canonical[35] * x322 +
              S_ikmn_canonical[39] * x328 + S_ikmn_canonical[40] * x331 + S_ikmn_canonical[40] * x335 +
              S_ikmn_canonical[41] * x347 + S_ikmn_canonical[42] * x337 + S_ikmn_canonical[43] * x350 + x441 + x445;
    outz[6] = S_ikmn_canonical[15] * x369 + S_ikmn_canonical[16] * x385 + S_ikmn_canonical[17] * x391 +
              S_ikmn_canonical[18] * x272 + S_ikmn_canonical[19] * x392 + S_ikmn_canonical[20] * x394 +
              S_ikmn_canonical[21] * x369 + S_ikmn_canonical[22] * x385 + S_ikmn_canonical[23] * x391 +
              S_ikmn_canonical[30] * x397 + S_ikmn_canonical[31] * x373 + S_ikmn_canonical[32] * x375 +
              S_ikmn_canonical[33] * x304 + S_ikmn_canonical[34] * x372 + S_ikmn_canonical[35] * x377 +
              S_ikmn_canonical[36] * x397 + S_ikmn_canonical[37] * x373 + S_ikmn_canonical[38] * x375 +
              S_ikmn_canonical[39] * x380 + S_ikmn_canonical[40] * x382 + S_ikmn_canonical[41] * x380 +
              S_ikmn_canonical[41] * x387 + S_ikmn_canonical[42] * x383 + S_ikmn_canonical[43] * x382 +
              S_ikmn_canonical[44] * x387 + x448 + x450;
    outz[7] = S_ikmn_canonical[15] * x399 + S_ikmn_canonical[16] * x409 + S_ikmn_canonical[17] * x412 +
              S_ikmn_canonical[18] * x399 + S_ikmn_canonical[19] * x409 + S_ikmn_canonical[20] * x412 +
              S_ikmn_canonical[21] * x287 + S_ikmn_canonical[22] * x394 + S_ikmn_canonical[23] * x413 +
              S_ikmn_canonical[30] * x414 + S_ikmn_canonical[31] * x402 + S_ikmn_canonical[32] * x403 +
              S_ikmn_canonical[33] * x414 + S_ikmn_canonical[34] * x402 + S_ikmn_canonical[35] * x403 +
              S_ikmn_canonical[36] * x237 + S_ikmn_canonical[37] * x377 + S_ikmn_canonical[38] * x404 +
              S_ikmn_canonical[39] * x407 + S_ikmn_canonical[40] * x407 + S_ikmn_canonical[40] * x408 +
              S_ikmn_canonical[41] * x410 + S_ikmn_canonical[42] * x408 + S_ikmn_canonical[43] * x410 +
              S_ikmn_canonical[44] * x411 + x449 + x450;
    outz[8] = S_ikmn_canonical[15] * x416 + S_ikmn_canonical[16] * x421 + S_ikmn_canonical[17] * x423 +
              S_ikmn_canonical[21] * x340 + S_ikmn_canonical[22] * x355 + S_ikmn_canonical[23] * x358 +
              S_ikmn_canonical[30] * x425 + S_ikmn_canonical[31] * x426 + S_ikmn_canonical[32] * x417 +
              S_ikmn_canonical[36] * x363 + S_ikmn_canonical[37] * x315 + S_ikmn_canonical[38] * x322 +
              S_ikmn_canonical[39] * x419 + S_ikmn_canonical[40] * x420 + S_ikmn_canonical[41] * x331 +
              S_ikmn_canonical[41] * x422 + S_ikmn_canonical[43] * x337 + S_ikmn_canonical[44] * x350 + x440 + x447;
    outz[9] = S_ikmn_canonical[18] * x416 + S_ikmn_canonical[19] * x421 + S_ikmn_canonical[20] * x423 +
              S_ikmn_canonical[21] * x310 + S_ikmn_canonical[22] * x344 + S_ikmn_canonical[23] * x353 +
              S_ikmn_canonical[33] * x425 + S_ikmn_canonical[34] * x426 + S_ikmn_canonical[35] * x417 +
              S_ikmn_canonical[36] * x359 + S_ikmn_canonical[37] * x365 + S_ikmn_canonical[38] * x320 +
              S_ikmn_canonical[40] * x419 + S_ikmn_canonical[41] * x328 + S_ikmn_canonical[42] * x420 +
              S_ikmn_canonical[43] * x335 + S_ikmn_canonical[43] * x422 + S_ikmn_canonical[44] * x347 + x442 + x446;
}

#define TET10_S_IKMN_SIZE 45


#endif /* SFEM_TET10_PARTIAL_ASSEMBLY_NEOHOOKEAN_OGDEN_INLINE_H */
