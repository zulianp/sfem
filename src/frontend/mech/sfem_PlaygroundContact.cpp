#include "sfem_PlaygroundContact.hpp"

#ifdef SFEM_ENABLE_RYAML

#include "sfem_CaseRead.hpp"
#include "sfem_ObstacleShape.hpp"

#include <cstdio>
#include <filesystem>
#include <system_error>

namespace sfem {

    using namespace case_read;

    namespace {
        const char *const BACKENDS[] = {"node_sdf", "ssmgc", "al_self"};
    }

    int build_contact(const ContactBuild &build, ContactSetup *setup) {
        const auto backend = read_string(build.node, "backend", "node_sdf");
        // Each backend's keys under contact.<backend>: another backend's are a mistake, not ignored.
        for (const char *other : BACKENDS) {
            if (backend != other && has(build.node, other)) {
                fprintf(stderr, "Playground: contact.%s is the %s backend's, but contact.backend is %s\n", other, other, backend.c_str());
                return SFEM_FAILURE;
            }
        }
        int err = SFEM_FAILURE;
        if (backend == "node_sdf") {
            err = build_contact_node_sdf(build, setup);
        } else if (backend == "ssmgc") {
            err = build_contact_ssmgc(build, setup);
        } else if (backend == "al_self") {
            err = build_contact_al_self(build, setup);
        } else {
            // mpgp (frictional contact by MPGP on the De Saxce cone) comes here.
            fprintf(stderr, "Playground: unknown contact.backend \"%s\" (node_sdf, ssmgc, al_self)\n", backend.c_str());
            return SFEM_FAILURE;
        }
        if (err != SFEM_SUCCESS) return SFEM_FAILURE;
        if (!setup->step && !setup->solver) {
            fprintf(stderr, "Playground: the %s contact backend built no step and no solver\n", backend.c_str());
            return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int read_rigid_obstacle(const ContactBuild &build, const bool several_grids, RigidObstacle *obstacle) {
        const auto node = child(build.node, "obstacle");
        if (!node.readable()) {
            fprintf(stderr, "Playground: the %s backend needs contact.obstacle\n", read_string(build.node, "backend", "node_sdf").c_str());
            return SFEM_FAILURE;
        }
        auto      m   = build.f->space()->mesh();
        const int dir = axis_of(read_string(node, "direction", "z"));
        if (dir < 0 || m->spatial_dimension() != 3) {
            fprintf(stderr, "Playground: contact.obstacle.direction must be x, y or z of a three-dimensional mesh\n");
            return SFEM_FAILURE;
        }
        obstacle->direction = dir;

        if (has(node, "sdf")) {
            // One grid, {file: ...}, or several, [{file: ...}, ...]: their union, each contact node
            // against the nearest (UnionObstacle), e.g. a fine grid around small features and a
            // coarse one around large ones. The output shows the first.
            auto                     s = child(node, "sdf");
            std::vector<std::string> files;
            if (s.is_seq()) {
                for (auto item : s.children()) files.push_back(build.config.resolve(read_string(item, "file", "")));
            } else {
                files.push_back(build.config.resolve(read_string(s, "file", "")));
            }
            if (files.size() > 1 && !several_grids) {
                fprintf(stderr, "Playground: several contact.obstacle.sdf grids are node_sdf's\n");
                return SFEM_FAILURE;
            }
            for (const auto &file : files) {
                auto grid = smesh::Grid<geom_t>::create_from_file(m->comm(), file);
                if (!grid) return SFEM_FAILURE;
                obstacle->sdfs.push_back(grid);
            }
            const auto file = files[0];
            obstacle->whole = [file]() { return smesh::Grid<geom_t>::create_from_file(Communicator::self(), file); };
            return SFEM_SUCCESS;
        }

        auto          s = child(node, "shape");
        ObstacleShape shape;
        const auto    type = read_string(s, "type", "hemisphere");
        if (type == "plane") {
            shape.type = ObstacleShape::Type::PLANE;
        } else if (type == "slope") {
            shape.type = ObstacleShape::Type::SLOPE;
        } else if (type == "staircase") {
            shape.type = ObstacleShape::Type::STAIRCASE;
        } else if (type == "hemisphere") {
            shape.type = ObstacleShape::Type::HEMISPHERE;
        } else {
            fprintf(stderr, "Playground: unknown contact.obstacle.shape \"%s\" (plane, slope, staircase, hemisphere)\n", type.c_str());
            return SFEM_FAILURE;
        }
        shape.dir        = dir;
        shape.plane      = read<real_t>(s, "plane", shape.plane);
        shape.slope      = read<real_t>(s, "slope", shape.slope);
        shape.slope_axis = has(s, "slope_axis") ? axis_of(read_string(s, "slope_axis", "")) : -1;
        shape.step_width = read<real_t>(s, "step_width", shape.step_width);
        shape.step_drop  = read<real_t>(s, "step_drop", shape.step_drop);
        shape.radius     = read<real_t>(s, "radius", shape.radius);
        shape.fillet     = read<real_t>(s, "fillet", shape.fillet);
        shape.grid_cells = read<int>(s, "grid_cells", shape.grid_cells);
        if (has(s, "center")) {
            auto center = read_list<real_t>(s, "center", {});
            if (center.size() != 3) {
                fprintf(stderr, "Playground: contact.obstacle.shape.center needs three coordinates\n");
                return SFEM_FAILURE;
            }
            shape.has_center = true;
            std::copy(center.begin(), center.end(), shape.center);
        }
        const BodyBox box  = build.box;
        auto          grid = create_obstacle_sdf(m->comm(), shape, box.lo, box.hi);
        if (!grid) return SFEM_FAILURE;
        obstacle->sdfs.push_back(grid);
        obstacle->whole = [shape, box]() { return create_obstacle_sdf(Communicator::self(), shape, box.lo, box.hi); };
        return SFEM_SUCCESS;
    }

    void RigidObstacle::write(const std::shared_ptr<Communicator> &comm, const smesh::Path &path) const {
        if (comm->rank() != 0 || sdfs.empty()) return;
        // A distributed run's ranks each hold a part of the grid: rank 0 builds it whole.
        auto            grid = comm->size() > 1 ? whole() : sdfs[0];
        std::error_code ec;
        std::filesystem::create_directories((path / "sdf").to_string(), ec);
        if (!grid || ec || grid->to_file(path / "sdf") != SMESH_SUCCESS) {
            fprintf(stderr, "Playground: unable to write the obstacle's grid to %s\n", (path / "sdf").c_str());
        }
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
