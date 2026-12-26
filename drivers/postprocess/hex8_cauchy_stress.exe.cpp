#include "sfem_API.hpp"

#include "sfem_aliases.hpp"

#include "hex8_linear_elasticity.hpp"
#include "hex8_mass.hpp"

// Paraview Frobenius norm
// sqrt("cauchy_stress.0" * "cauchy_stress.0" + 2 * "cauchy_stress.1" * "cauchy_stress.1" + 2 * "cauchy_stress.2" * "cauchy_stress.2" +  "cauchy_stress.3" * "cauchy_stress.3" +  2 * "cauchy_stress.4" * "cauchy_stress.4" +"cauchy_stress.5" * "cauchy_stress.5")

int main(int argc, char *argv[]) {
    auto ctx  = sfem::initialize(argc, argv);
    auto comm = ctx->communicator();

    if (argc != 8) {
        if (!comm->rank()) {
            fprintf(stderr, "usage: %s <hex8_mesh> <mu> <lambda> <ux> <uy> <uz> <output_prefix>\n", argv[0]);
        }

        return EXIT_FAILURE;
    }

    auto        hex8_mesh     = sfem::Mesh::create_from_file(comm, smesh::Path(argv[1]));
    real_t      mu            = atof(argv[2]);
    real_t      lambda        = atof(argv[3]);
    auto        ux            = smesh::Buffer<real_t>::from_file(smesh::Path(argv[4]));
    auto        uy            = smesh::Buffer<real_t>::from_file(smesh::Path(argv[5]));
    auto        uz            = smesh::Buffer<real_t>::from_file(smesh::Path(argv[6]));
    const char *output_prefix = argv[7];

    const ptrdiff_t nnodes = hex8_mesh->n_nodes();

    auto stress = sfem::create_host_buffer<real_t>(6, nnodes);
    auto mass   = sfem::create_host_buffer<real_t>(nnodes);

    {
        SFEM_TRACE_SCOPE("hex8_linear_elasticity_l2_project_cauchy_stress");
        hex8_linear_elasticity_l2_project_cauchy_stress(hex8_mesh->n_elements(),
                                                        nnodes,
                                                        hex8_mesh->elements(0)->data(),
                                                        hex8_mesh->points()->data(),
                                                        mu,
                                                        lambda,
                                                        1,
                                                        ux->data(),
                                                        uy->data(),
                                                        uz->data(),
                                                        1,
                                                        stress->data()[0],
                                                        stress->data()[1],
                                                        stress->data()[2],
                                                        stress->data()[3],
                                                        stress->data()[4],
                                                        stress->data()[5]);
    }

    {
        SFEM_TRACE_SCOPE("hex8_assemble_lumped_mass");
        hex8_assemble_lumped_mass(
                hex8_mesh->n_elements(), nnodes, hex8_mesh->elements(0)->data(), hex8_mesh->points()->data(), 1, mass->data());
    }

    {
        SFEM_TRACE_SCOPE("ediv");

        auto s = stress->data();
        auto m = mass->data();

#pragma omp parallel for
        for (int k = 0; k < 6; k++) {
            for (ptrdiff_t i = 0; i < nnodes; i++) {
                assert(s[k][i] == s[k][i]);
                assert(m[i] == m[i]);

                s[k][i] /= m[i];
            }
        }
    }

    std::string path_output_format = std::string(output_prefix) + ".%d." + std::string(smesh::TypeToString<real_t>::value());
    stress->to_files(smesh::Path(path_output_format));
    return EXIT_SUCCESS;
}
