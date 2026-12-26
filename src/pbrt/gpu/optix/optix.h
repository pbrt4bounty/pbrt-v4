// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_GPU_OPTIX_OPTIX_H
#define PBRT_GPU_OPTIX_OPTIX_H

#include <pbrt/pbrt.h>

#include <pbrt/base/light.h>
#include <pbrt/base/material.h>
#include <pbrt/base/medium.h>
#include <pbrt/base/shape.h>
#include <pbrt/base/texture.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/pstd.h>
#include <pbrt/wavefront/workitems.h>
#include <pbrt/wavefront/workqueue.h>

#include <optix.h>

#include <cstdint>

namespace pbrt {

class BilinearPatchMesh;

struct TriangleMeshRecord {
    const TriangleMesh *mesh = nullptr;
    Material material;
    FloatTexture alphaTexture;
    pstd::span<Light> areaLights;
    MediumInterface *mediumInterface;
    // Per-triangle material remapping, local to this mesh only.
    // localMaterialIndices[primitiveIndex] is an index into
    // localMaterials (0 = the shape's material, fallback for -1).
    // nullptr means "no remapping" and the caller must use `material`.
    // The table holds kMaxMaterialsPerMesh + 1 entries: slot 0 is the
    // fallback plus up to kMaxMaterialsPerMesh distinct global
    // material indices, matching the CPU limit in scene.cpp.
    const uint8_t *localMaterialIndices = nullptr;
    int localMaterialCount = 0;
    Material localMaterials[kMaxMaterialsPerMesh + 1];
};

struct BilinearMeshRecord {
    const BilinearPatchMesh *mesh;
    Material material;
    FloatTexture alphaTexture;
    pstd::span<Light> areaLights;
    MediumInterface *mediumInterface;
};

struct QuadricRecord {
    Shape shape;
    Material material;
    FloatTexture alphaTexture;
    Light areaLight;
    MediumInterface *mediumInterface;
};

// Native OptiX sphere primitive. The GAS stores the baked render-space
// center and rendered radius; this record only carries the shape (for
// InteractionFromIntersection) and its object-from-render transform.
struct SphereRecord {
    const Sphere *sphere = nullptr;
    const Transform *objectFromRender = nullptr;
    Material material;
    FloatTexture alphaTexture;
    Light areaLight;
    MediumInterface *mediumInterface;
};

struct CurveRecord {
    Material material;
    MediumInterface *mediumInterface;
};

struct RayIntersectParameters {
    OptixTraversableHandle traversable;

    const RayQueue *rayQueue;

    // closest hit
    RayQueue *nextRayQueue;
    EscapedRayQueue *escapedRayQueue;
    HitAreaLightQueue *hitAreaLightQueue;
    MaterialEvalQueue *basicEvalMaterialQueue, *universalEvalMaterialQueue;
    MediumSampleQueue *mediumSampleQueue;

    // shadow rays
    ShadowRayQueue *shadowRayQueue;
    SOA<PixelSampleState> pixelSampleState;

    // Subsurface scattering...
    SubsurfaceScatterQueue *subsurfaceScatterQueue;
};

}  // namespace pbrt

#endif  // PBRT_GPU_OPTIX_OPTIX_H
