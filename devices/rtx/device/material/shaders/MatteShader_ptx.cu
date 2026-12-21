/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "gpu/gpu_decl.h"
#include "gpu/gpu_objects.h"
#include "gpu/shadingState.h"
#include "gpu/shading_api.h"

using namespace visrtx;

VISRTX_CALLABLE void __direct_callable__init(MatteShadingState *shadingState,
    const FrameGPUData *fd,
    const SurfaceHit *hit,
    const MaterialGPUData::Matte *md)
{
  vec4 color = getMaterialParameter(*fd, md->color, *hit);
  float opacity = getMaterialParameter(*fd, md->opacity, *hit).x;

  shadingState->baseColor = vec3(color);
  shadingState->normal = hit->Ns;
  shadingState->opacity =
      adjustedMaterialOpacity(color.w * opacity, md->alphaMode, md->cutoff);

  // Fall back to the geometric normal if hit->Ns is NaN (e.g. coincident
  // curve control points) or zero-length. Negated comparison catches both
  // since NaN compares false to anything.
  if (!(glm::dot(shadingState->normal, shadingState->normal) > 1e-12f))
    shadingState->normal = hit->Ng;
}

// Lambertian continuation: cosine-weighted direction around the shading normal
// (the axis of evalBsdf's NdotL), exactly like the diffuse lobe of the
// physicallyBased material. f*cos/pdf collapses to the albedo; the pdf is the
// one evaluatePdf reports, so the MIS weights of NEE and of this ray sum to 1.
VISRTX_CALLABLE NextRay __direct_callable__nextRay(
    const MatteShadingState *shadingState,
    const Ray *,
    RandState *rs,
    const NextRayQmc *qmc)
{
  const vec3 N = shadingState->normal;
  int qmcCursor = 0;
  const float u = nextRayUniform(rs, qmc, qmcCursor);
  const float v = nextRayUniform(rs, qmc, qmcCursor);
  const vec3 wi = sampleHemisphere(u, v, N);
  const float NdotL = dot(N, wi);
  if (!(NdotL > 0.0f))
    return NextRay{N, vec3(0.0f), 0.0f};
  return NextRay{wi, shadingState->baseColor, NdotL * kInvPi, NEXT_RAY_DIFFUSE};
}

VISRTX_CALLABLE
vec3 __direct_callable__evaluateTint(const MatteShadingState *shadingState)
{
  return shadingState->baseColor;
}

VISRTX_CALLABLE
float __direct_callable__evaluateOpacity(const MatteShadingState *shadingState)
{
  return shadingState->opacity;
}

VISRTX_CALLABLE
vec3 __direct_callable__evaluateEmission(
    const MatteShadingState *shadingState, const vec3 *outgoingDir)
{
  return vec3(0.0f, 0.0f, 0.0f);
}

VISRTX_CALLABLE
vec3 __direct_callable__evaluateTransmission(
    const MatteShadingState *shadingState)
{
  return vec3(0.0f);
}

VISRTX_CALLABLE
vec3 __direct_callable__evaluateNormal(const MatteShadingState *shadingState)
{
  return shadingState->normal;
}

// Lambertian f*cos. `wo` is unused -- the lobe is isotropic -- but kept for
// signature parity across materials. Gates on the state's normal, which is
// hit->Ns except where init() substituted Ng for a degenerate one; using
// hit->Ns here instead would shade those hits with the NaN normal that
// fallback exists to replace.
VISRTX_CALLABLE vec3 __direct_callable__evalBsdf(
    const MatteShadingState *shadingState, const vec3 *wo, const vec3 *wi)
{
  const float NdotL = fmaxf(0.0f, dot(shadingState->normal, *wi));
  return shadingState->baseColor * kInvPi * NdotL;
}

// Solid-angle density of nextRay's cosine-weighted sampling, for the MIS of
// NEE (lights, environment) against the continuation ray. Must be the value
// nextRay reports in NextRay.pdf for the same direction. `wo` is unused: the
// lobe does not depend on it.
VISRTX_CALLABLE float __direct_callable__evaluatePdf(
    const MatteShadingState *shadingState, const vec3 *, const vec3 *wi)
{
  return fmaxf(0.0f, dot(shadingState->normal, *wi)) * kInvPi;
}
