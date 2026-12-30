#ifndef SFEM_UNPROJECTED_TEST_MATERIAL_HPP
#define SFEM_UNPROJECTED_TEST_MATERIAL_HPP

#include "sfem_API.hpp"
#include "sfem_OpFactory.hpp"
#include "sfem_TimeScheme.hpp"

#include <memory>
#include <string>
#include <vector>

namespace sfem {
    namespace test {

        // A material whose tangent cannot be projected: every generated energy can, so this one hides it.
        // Tests register it as "Unprojected", with the parameters of StableNeoHookean.
        class Unprojected final : public Op, public TimeSteppable {
        public:
            explicit Unprojected(const std::shared_ptr<Op> &material) : material(material) {}

            static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space) {
                return std::make_unique<Unprojected>(sfem::create_op(space, "StableNeoHookean", EXECUTION_SPACE_HOST));
            }
#ifdef SFEM_ENABLE_RYAML
            std::shared_ptr<Op> create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                 const ryml::ConstNodeRef             &node) override {
                return std::make_shared<Unprojected>(material->create_from_yaml(space, node));
            }
#endif

            bool tangent_projection_supported() const override { return false; }

            void set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) override {
                std::dynamic_pointer_cast<TimeSteppable>(material)->set_time_scheme(scheme);
            }

            const char *name() const override { return "Unprojected"; }
            bool        is_linear() const override { return false; }
            bool        energy_or_potential_based() const override { return true; }
            int         initialize(const std::vector<std::string> &blocks) override { return material->initialize(blocks); }
            int         update(const real_t *const x) override { return material->update(x); }
            ptrdiff_t   n_dofs_domain() const override { return material->n_dofs_domain(); }
            ptrdiff_t   n_dofs_image() const override { return material->n_dofs_image(); }
            int         value(const real_t *x, real_t *const out) override { return material->value(x, out); }
            int         gradient(const real_t *const x, real_t *const out) override { return material->gradient(x, out); }
            int         apply(const real_t *const x, const real_t *const h, real_t *const out) override {
                return material->apply(x, h, out);
            }
            int value_steps(const real_t       *x,
                            const real_t       *h,
                            const int           nsteps,
                            const real_t *const steps,
                            real_t *const       out) override {
                return material->value_steps(x, h, nsteps, steps, out);
            }
            bool hessian_block_diag_sym_supported() const override { return material->hessian_block_diag_sym_supported(); }
            int  hessian_block_diag_sym(const real_t *const x, real_t *const values) override {
                return material->hessian_block_diag_sym(x, values);
            }
            int hessian_diag(const real_t *const x, real_t *const values) override { return material->hessian_diag(x, values); }
            int hessian_crs(const real_t *const  x,
                            const count_t *const rowptr,
                            const idx_t *const   colidx,
                            real_t *const        values) override {
                return material->hessian_crs(x, rowptr, colidx, values);
            }
            int hessian_bsr(const real_t *const  x,
                            const count_t *const rowptr,
                            const idx_t *const   colidx,
                            real_t *const        values) override {
                return material->hessian_bsr(x, rowptr, colidx, values);
            }

        private:
            std::shared_ptr<Op> material;
        };

    }  // namespace test
}  // namespace sfem

#endif  // SFEM_UNPROJECTED_TEST_MATERIAL_HPP
