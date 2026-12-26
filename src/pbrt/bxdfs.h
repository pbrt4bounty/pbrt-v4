// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_BXDFS_H
#define PBRT_BXDFS_H

#include <pbrt/pbrt.h>

#include <pbrt/base/bxdf.h>
#include <pbrt/interaction.h>
#include <pbrt/media.h>
#include <pbrt/options.h>
#include <pbrt/util/math.h>
#include <pbrt/util/memory.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/scattering.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/taggedptr.h>
#include <pbrt/util/vecmath.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <string>

namespace pbrt {

#if defined (PBRT_WITH_DISNEY)
// DisneyBxDF Definition
class DisneyBxDF {
  public:
    // DisneyBxDF Public Methods
    DisneyBxDF() = default;
    PBRT_CPU_GPU
    DisneyBxDF(SampledSpectrum color, Float eta, Float roughness, Float specular,
               Float clearcoat, Float metallic, Float subsurface, Float sheen,
               Float sheenTint, Float clearcoatGloss, Float specularTint,
               Float anisotropic, Float transmission, Float Lum, bool isSpecular)
        : Lum(Lum),
          color(color),
          eta(eta),
          roughness(roughness),
          specular(specular),
          sheen(sheen),
          clearcoat(clearcoat),
          subsurface(subsurface),
          metallic(metallic),
          sheenTint(sheenTint),
          clearcoatGloss(clearcoatGloss),
          isSpecular(isSpecular),
          anisotropic(anisotropic),
          transmission(transmission),
          specularTint(specularTint) {
        // absorption = SampledSpectrum(0.f);
        // metallic = 0.0f;
        //  subsurface = 0.0f;
        //  specular = 1.f;
        //  roughness = 0.2f;
        // specularTint = 0.0f;
        // anisotropic = 0.0f;
        // sheen = 0.0f;
        // sheenTint = 0.0f;
        // clearcoat = 0.0f;
        // clearcoatGloss = 1.0f;
        // transmission = 0.0f;
        twoSided = true;
        Vector2f a = aniso_to_axay();
        ggx = TrowbridgeReitzDistribution(a.x, a.y);
    }

    PBRT_CPU_GPU
    Float SchlickFresnel(Float u) const {
        Float m = Clamp(1.f - u, 0.0f, 1.0f);
        Float m2 = m * m;
        return m2 * m2 * m;
    }

    PBRT_CPU_GPU
    Float GTR1(Float cosTheta, Float a) const {
        if (a >= 1.f)
            return InvPi;
        Float a2 = a * a;
        Float t = 1.f + (a2 - 1) * cosTheta * cosTheta;
        return (a2 - 1.f) / (Pi * logf(a2) * t);
    }

    PBRT_CPU_GPU
    Float GTR2(Float cosTheta, Float a) const {
        Float a2 = a * a;
        Float t = 1.0f + (a2 - 1.0f) * cosTheta * cosTheta;
        return a2 / (Pi * t * t);
    }

    PBRT_CPU_GPU
    Float SmithGGXVN(Vector3f w, Float a) const {
        Float a2 = a * a;
        Float th = TanTheta(w);
        Float th2 = th * th;
        Float root = sqrtf(1.f + a2 * th2);
        return 2.0f / (1.f + root);
    }

    PBRT_CPU_GPU
    Float SchlickF0FromEta(Float eta) const { return Sqr(eta - 1.f) / Sqr(eta + 1.f); }

    // Change 11: separable Smith G2 = G1(wo)*G1(wi), as Disney
    // defines it (Burley 2015; ref-1 DisneyMicrofacetDistribution::G,
    // referencias/disney.cpp l.352-355) and as the clearcoat already uses
    // via SmithGGXVN. pbrt's additive form 1/(1+Lambda(wo)+Lambda(wi)) is
    // always >= the product (except at normal incidence): ~2% brighter at
    // 60 degrees and up to ~33% brighter at grazing angles with alpha=0.5.
    // G does not enter the PDF or the sampling, so Sample_f/BRDF_PDF are
    // unaffected.
    PBRT_CPU_GPU
    Float G_sep(Vector3f wo, Vector3f wi) const {
        return ggx.G1(wo) * ggx.G1(wi);
    }

    PBRT_CPU_GPU
    Vector2f aniso_to_axay() const {
        Float r2 = Sqr(roughness);
        if (anisotropic == 0) 
        {
            Float a = std::max<Float>(0.001f, r2);
            return Vector2f(a, a);
        }
        Float aspect = sqrtf(1.0f - 0.9f * anisotropic);
        Float ax = std::max<Float>(0.001f, r2 / aspect);
        Float ay = std::max<Float>(0.001f, r2 * aspect);
        return Vector2f(ax, ay);
    }

    PBRT_CPU_GPU
    Float calc_eta() const {
        Float eta_m = eta;
        if (isSpecular)
            eta_m = (2.0f / (1.0f - sqrtf(0.08f * specular))) - 1.0f;
        eta_m = std::max<Float>(1.001f, eta_m);
        return eta_m;
    }

    // Relative index of refraction for the half-vector
    // wh = Normalize(wi * etap + wo): eta_m if wo is in the upper hemisphere,
    // 1/eta_m if it is in the lower one. Single source of this rule, shared
    // by BRDF_F, BRDF_PDF and the backfacing check in Sample_f.
    PBRT_CPU_GPU
    Float etapFromWo(Vector3f wo, Float eta_m) const {
        return CosTheta(wo) > 0.f ? eta_m : 1.f / eta_m;
    }

    PBRT_CPU_GPU
    Vector3f SampleCoating(Vector3f wo, Point2f u) const {
        Float gloss = Lerp(clearcoatGloss, 0.1f, 0.001f);
        Float alpha2 = gloss * gloss;
        Float cosTheta = sqrtf(std::max<Float>(
            0.0001f, (1.0f - powf(alpha2, 1.0f - u.x)) / (1.0f - alpha2)));
        Float sinTheta = sqrtf(std::max<Float>(0.0001f, 1.0f - cosTheta * cosTheta));
        Float phi = 2.0f * Pi * u.y;

        // half vector
        Vector3f wh = Vector3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta);
        if (CosTheta(wo) * CosTheta(wh) <= 0.0f)
            wh *= -1.f;
        // reflect
        return Normalize(2.0f * Dot(wh, wo) * wh - wo);  
    }

    PBRT_CPU_GPU
    void ComputeWeights(Float &sr, Float &dr, Float &dt, Float &cr, Float &trr, Float &tsr,
                        Float frDielectric, BxDFReflTransFlags sampleFlags) const {
        Float m = metallic;
        Float d = (1.0f - metallic);
        Float t = (1.f - transmission);

        Float drw = (1.f-subsurface)*d;
        Float dtw = subsurface*d;

        Float specR = frDielectric;
        Float specT = 1.f - specR;

        Float sw = m + d;
        Float cw = clearcoat;

        if (!(sampleFlags & BxDFReflTransFlags::Reflection)) {
            drw = 0; specR = 0; cw = 0; sw = 0;
        }
        if (!(sampleFlags & BxDFReflTransFlags::Transmission)) {
            dtw = 0; specT = 0;
        }
        Float norm = 1.f;
        //brdf
        if (sw == 0 && drw == 0 && dtw == 0 && cw == 0)
            norm = 0;
        else
            norm = 1.0f / (sw + drw + dtw + cw);
        sr = sw * norm * t;
        dr = drw * norm * t;
        dt = dtw * norm * t;
        cr = cw * norm * t;
        //bsdf
        if (specR == 0 && specT == 0)
            norm = 0;
        else
            norm = 1.f / (specR + specT);
        trr = specR * norm * transmission;
        tsr = specT * norm * transmission;
    }

    PBRT_CPU_GPU
    SampledSpectrum DisneyDiffuseF(Vector3f wo, Vector3f wi, Vector3f wh) const {
        Float rc = std::max<Float>(0.001f, roughness);
        Float Fo = SchlickFresnel(CosTheta(wo)), Fi = SchlickFresnel(CosTheta(wi));
        Float c2 = Dot(wi, wh);
        Float Fd90 = 0.5f + 2.f * rc * c2 * c2;
        Float Fd = Lerp(Fi, 1.0f, Fd90) * Lerp(Fo, 1.0f, Fd90);

        return color * InvPi * Fd * (1.0f - metallic)*(1.f-subsurface);
    }

    // Change 10: retroreflective lobe adapted from ref-1
    // (referencias/disney.cpp, DisneyRetro::f l.181-193; Burley 2015 eq (4)).
    // In ref-1 it is a standalone BxDF with the same weight as the diffuse
    // one and the same PDF (cosine, since it is BSDF_DIFFUSE), so here it is
    // added to the diffuse lobe's f in BRDF_F without touching ComputeWeights,
    // Sample_f or BRDF_PDF. Weight identical to diffuse/sheen:
    // (1-metallic)*(1-subsurface).
    PBRT_CPU_GPU
    SampledSpectrum DisneyRetroF(Vector3f wo, Vector3f wi, Vector3f wh) const {
        Float rc = std::max<Float>(0.001f, roughness);
        Float Fo = SchlickFresnel(AbsCosTheta(wo)),
              Fi = SchlickFresnel(AbsCosTheta(wi));
        Float c2 = Dot(wi, wh);
        // Rr = 2*roughness*cos²(θd)
        Float Rr = 2.f * rc * c2 * c2;
        return color * InvPi * Rr * (Fo + Fi + Fo * Fo * (Rr - 1.f)) *
               (1.f - metallic) * (1.f - subsurface);
    }

    PBRT_CPU_GPU
    SampledSpectrum DisneySubsurfaceF(Vector3f wo, Vector3f wi, Vector3f wh) const {
        Float rc = std::max<Float>(0.001f, roughness);
        Float FL = SchlickFresnel(AbsCosTheta(wi)); Float FV = SchlickFresnel(AbsCosTheta(wo));
        Float c2 = Dot(wi, wh);
        // Change 8 (official disney.brdf from wdas/brdf, Hanrahan-Krueger
        // branch l.110-115): the dt lobe replicates the "ss" profile. Before,
        // Fss90 used the Fd90 form (0.5+2*r*c2^2) and raw Fss was returned;
        // now Fss90 = LdotH^2*roughness and the HK profile
        // ss = 1.25*(Fss*(1/(cos_i+cos_v)-.5)+.5) is applied. (rc==roughness:
        // GetBxDF already clamps roughness to [0.001,1].)
        // Float Fss90 = 0.5f + 2.f * rc * c2 * c2;  // previous (Fd90 form)
        Float Fss90 = c2 * c2 * rc;
        Float Fss = Lerp(FL, 1.0f, Fss90) * Lerp(FV, 1.0f, Fss90);
        Float ss = 1.25f * (Fss * (1.f / (AbsCosTheta(wi) + AbsCosTheta(wo)) - 0.5f) + 0.5f);
        // Change 9: aligned with the official disney.brdf, which uses Cdlin
        // (linear) for all of the diffuse (Fd and ss). The sqrt from change 7
        // came from SampleDisneyDiffuse (sampling function) of reference 1,
        // and the references are conceptual only. With both lobes linear,
        // the dr/dt mix exactly reproduces mix(Fd,ss,subsurface)*Cdlin.
        SampledSpectrum s = color;
        // SampledSpectrum s = Pow(color, 0.5f);// change 7 (ref. 1/Schutte, sampling)
        return InvPi * s * ss * (1.f - metallic) * subsurface;
    }

    PBRT_CPU_GPU
    SampledSpectrum BRDF_F(Vector3f wo, Vector3f wi, TransportMode mode) const {
        
        Float cosTheta_o = CosTheta(wo), cosTheta_i = CosTheta(wi);
        bool reflect = cosTheta_i * cosTheta_o > 0;
        
        SampledSpectrum bsdf(0);
        SampledSpectrum brdf(0);

        SampledSpectrum Ctint = Lum > 0 ? (color / Lum) : SampledSpectrum(1.f);
        Float eta_m = calc_eta();
        //bsdf
        if (transmission > 0) {
            Float etap = 1.f;
            if (!reflect)
                etap = etapFromWo(wo, eta_m);
            Vector3f wh = wi * etap + wo;
            wh = Normalize(wh);
            wh = FaceForward(wh, Normal3f(0, 0, 1));
            bool calc = true;
            // Discard backfacing microfacets
            if (Dot(wh, wi) * cosTheta_i < 0 || Dot(wh, wo) * cosTheta_o < 0)
                calc = false;
            if (calc)
            if (reflect) {
                Float D = ggx.D(wh);
                SampledSpectrum F = SampledSpectrum(FrDielectric(Dot(wo, wh), eta_m));// dielectric fresnel
                // Float G = ggx.G(wo,wi);  // disabled (change 11): pbrt's additive form
                Float G = G_sep(wo, wi);
                Float J = 1.f / std::abs(4.f * CosTheta(wo) * CosTheta(wi));
                bsdf = (D * F * G) * J;
            } else {
                Float F = FrDielectric(Dot(wo, wh), eta_m);
                Float D = ggx.D(wh);
                // Float G = ggx.G(wo,wi);  // disabled (change 11): pbrt's additive form
                Float G = G_sep(wo, wi);
                Float denom = Sqr(Dot(wi, wh) + Dot(wo, wh) / etap);
                SampledSpectrum specColor = Pow(color, 0.5f);
                SampledSpectrum ft(specColor * (1.f - F) * D * G *
                                   std::abs(Dot(wi, wh) * Dot(wo, wh) /
                                            (CosTheta(wi) * CosTheta(wo) * denom)));
                if (mode == TransportMode::Radiance)
                    ft /= Sqr(etap);
                bsdf = SampledSpectrum(ft);
            }
        }
        //brdf
        if (transmission < 1.f)
        if (!reflect) {
            // transmittance
            if (subsurface > 0.0f) {
                Vector3f wh = wi + wo;
                wh = Normalize(wh);
                SampledSpectrum subs = DisneySubsurfaceF(wo, wi, wh);
                brdf = subs;
            }
        } else {
            if (wo.z < 0) {
                wo = -wo;
                wi = -wi;
            }
            Vector3f wh = wi + wo;
            wh = Normalize(wh);
            wh = FaceForward(wh, Normal3f(0, 0, 1));
                       
            Float FH = SchlickFresnel(Dot(wi, wh));

            // main reflection
            Float D = ggx.D(wh);
            SampledSpectrum FD =SampledSpectrum(FrDielectric(Dot(wo, wh), eta_m));//dielectric fresnel
            // specularTint (ref-1 DisneyFresnel, change 6: the
            // tint is applied to the metallic lobe's R0 — it scales the R0
            // derived from the IOR and mixes it with baseColor by metallic —,
            // not to the dielectric lobe. Effect only for 0 < metallic < 1;
            // at the extremes it is discarded (metallic=0 picks the
            // dielectric, metallic=1 picks baseColor).
            // if (specularTint>0) { Cspec0 = SchlickF0FromEta(eta_m)*Ctint;
            //  SchlickF = Lerp(FH, Cspec0, 1); FD = Lerp(specularTint, FD, SchlickF); }
            //  // disabled: the tint was mixed on the dielectric side
            SampledSpectrum R0 = SchlickF0FromEta(eta_m) *
                                 Lerp(specularTint, SampledSpectrum(1.f), Ctint);
            R0 = Lerp(metallic, R0, color);
            // SampledSpectrum FM = Lerp(FH, color, SampledSpectrum(1.f));//metallic fresnel
            SampledSpectrum FM = Lerp(FH, R0, SampledSpectrum(1.f));//metallic fresnel

            SampledSpectrum F = Lerp(metallic, FD, FM);
            // Float G = ggx.G(wo,wi);  // disabled (change 11): pbrt's additive form
            Float G = G_sep(wo, wi);

            // coating
            // Note change 5: the standard microfacet form
            // (real Smith G1 + Jacobian J) is kept instead of the official
            // Disney form (.25*Gr*Fr*Dr, without J and with smithG_GGX ~4x
            // darker). The BRDF_PDF pdf is the exact induced density of
            // SampleCoating.
            Float Dc = GTR1(CosTheta(wh), Lerp(clearcoatGloss, .1f, .001f));
            Float Fc = Lerp(FH, .04f, 1.0f);
            Float Gc = SmithGGXVN(wo, .25f) * SmithGGXVN(wi, .25f);

            Float J = 1.f / std::abs(4.f * CosTheta(wo) * CosTheta(wi));
            SampledSpectrum spec = (D * F * G) * J;
            SampledSpectrum diffuse = DisneyDiffuseF(wo, wi, wh);
            // Change 10: the retro is added to the diffuse (same sampling
            // lobe and same cosine PDF; see DisneyRetroF). There is no old
            // code to disable: this is a pure addition to BRDF_F.
            diffuse += DisneyRetroF(wo, wi, wh);
            Float coat = (Dc * Fc * Gc) * J;
            SampledSpectrum coating = SampledSpectrum(clearcoat * coat);// * 0.25
            
            // sheen
            // (ref-1: the sheen is added inside the diffuse lobe's weight;
            //  here that weight is the same one used by DisneyDiffuseF:
            //  (1-metallic)*(1-subsurface))
            SampledSpectrum tintF = Lerp(sheenTint, SampledSpectrum(1), Ctint);
            // SampledSpectrum sheenC = FH * sheen * tintF;  // disabled: without the diffuse lobe's weight, the sheen showed up on metallics and subsurface
            SampledSpectrum sheenC = FH * sheen * tintF * (1.f - metallic) * (1.f - subsurface);

            brdf = diffuse + sheenC + spec + coating;
        }
        return Lerp(transmission, brdf, bsdf);
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        return BRDF_F(wo, wi, mode);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        bool flip = false;
        
        Vector3f wi(0, 0, 0);
        BxDFFlags flag = BxDFFlags::Unset;

        Vector3f wm = ggx.Sample_wm(wo, u);
        Float eta_m = calc_eta();

        Float F = FrDielectric(Dot(wo, wm), eta_m);
        Float sr, cr, dr, dt, trr, tsr;
        ComputeWeights(sr, dr, dt, cr, trr, tsr, F, sampleFlags);

        Float coatingTh = sr + cr;
        Float diffuseTh = coatingTh + dr;
        Float subsurfaceTh = diffuseTh + dt;
        Float trrTh = subsurfaceTh + trr;
        Float tsrTh = trrTh + tsr;

        Float etap = 1.f;
        if (uc <= sr) {
            if (wo.z < 0) {
                wo = -wo;
                flip = true;
            }
            wm = ggx.Sample_wm(wo, u);
            // specular reflection sampling
            if (CosTheta(wo) * CosTheta(wm) <= 0.0f)
                wm = -wm;
            wi = Reflect(wo, wm);
            if (!SameHemisphere(wo, wi))
                return {};
            flag = BxDFFlags::GlossyReflection;
        } else if (uc > sr && uc <= coatingTh) {
            if (wo.z < 0) {
                wo = -wo;
                flip = true;
            }
            // coating reflection sampling
            wi = SampleCoating(wo, u);
            if (!SameHemisphere(wo, wi))
                return {};
            flag = BxDFFlags::GlossyReflection;
        } else if (uc > coatingTh && uc <= diffuseTh) {
            // diffuse reflection sampling
            wi = SampleCosineHemisphere(u);
            if (wo.z < 0)
                wi.z *= -1;
            flag = BxDFFlags::DiffuseReflection;

        } else if (uc > diffuseTh && uc <= subsurfaceTh) {
            // diffuse Transmission sampling
            wi = SampleCosineHemisphere(u);
            if (wo.z > 0)
                wi.z *= -1;
            flag = BxDFFlags::DiffuseTransmission;
        } else if (uc > subsurfaceTh && uc <= trrTh) 
        {
            // specular reflection sampling
            if (CosTheta(wo) * CosTheta(wm) <= 0.0f)
                wm = -wm;
            wi = Reflect(wo, wm);
            if (!SameHemisphere(wo, wi))
                return {};
            flag = BxDFFlags::GlossyReflection;
        } else if (uc > trrTh && uc <= tsrTh) {
            if (wm.z < 0.0)
                wm = -wm;
            bool tir = !Refract(wo, (Normal3f)wm, eta_m, &etap, &wi);
            if (SameHemisphere(wo, wi) || wi.z == 0 || tir)
                return {};
            // The two etap rules must agree: Refract picks based on the
            // orientation of wm, BRDF_F/BRDF_PDF based on the hemisphere of
            // wo. If they disagree, the check below would not reproduce the
            // one from the PDF.
            // Active only without NDEBUG and only on CPU (assert does not
            // exist in the CUDA device path).
#if !defined(NDEBUG) && !defined(__CUDA_ARCH__)
            assert(std::abs(etap - etapFromWo(wo, eta_m)) < 1e-5f);
#endif
            // Discard backfacing microfacets, same as BRDF_F/BRDF_PDF:
            // without this the sample would have pdf = 0 with f evaluated
            // below, risking 0/0 in the integrator. wh uses the shared
            // etapFromWo rule to be identical to the PDF computation.
            Vector3f wh = Normalize(wi * etapFromWo(wo, eta_m) + wo);
            wh = FaceForward(wh, Normal3f(0, 0, 1));
            if (Dot(wh, wi) * CosTheta(wi) < 0 || Dot(wh, wo) * CosTheta(wo) < 0)
                return {};
            flag = BxDFFlags::GlossyTransmission;
        }
        else
            return {};

        Float pdf = BRDF_PDF(wo, wi, sampleFlags);
        SampledSpectrum fd = BRDF_F(wo, wi, mode);
        if (flip)
            wi = -wi;
        return BSDFSample(fd, wi, pdf, flag, etap);
    }
    
    PBRT_CPU_GPU
    Float BRDF_PDF(Vector3f wo, Vector3f wi, BxDFReflTransFlags sampleFlags) const {
        
        Float cosTheta_o = CosTheta(wo), cosTheta_i = CosTheta(wi);
        bool reflect = cosTheta_i * cosTheta_o > 0;
        Float eta_m = calc_eta();
        float etap = 1.f;
        if (!reflect)
            etap = etapFromWo(wo, eta_m);
        
        Vector3f wh = wi * etap + wo;
        wh = Normalize(wh);
        wh = FaceForward(wh, Normal3f(0, 0, 1));
        
        Float F = FrDielectric(Dot(wo, wh), eta_m);
        Float sr, cr, dr, dt, trr, tsr;
        ComputeWeights(sr, dr, dt, cr, trr, tsr, F, sampleFlags);

        if (reflect) {
            if (wo.z < 0) {
                wo = -wo;
                wi = -wi;
                wh = wi + wo;
                wh = Normalize(wh);
                wh = FaceForward(wh, Normal3f(0, 0, 1));
            }

            Float absCosWh = AbsCosTheta(wh);
            Float J = 1.0f / (4.f * AbsDot(wo, wh));

            // The trr lobe is sampled as a specular reflection, so its
            // PDF is the same as the specular lobe's.
            Float pdfSpec = ggx.PDF(wo, wh) * J;
            Float pdfDiff = CosineHemispherePDF(AbsCosTheta(wi));

            Float Dc = GTR1(absCosWh, Lerp(clearcoatGloss, .1f, .001f));
            Float pdfCc = (Dc * absCosWh) * J;

            return pdfSpec * (sr + trr) + pdfDiff * dr + pdfCc * cr;
        } else
        {
            Float specTransPdf = 0;
            Float diffTransPdf = 0;
            if (transmission > 0) {
                bool calc = true;
                // Discard backfacing microfacets
                if (Dot(wh, wi) * cosTheta_i < 0 || Dot(wh, wo) * cosTheta_o < 0)
                    calc = false;
                if (calc) {
                    Float denom = Sqr(Dot(wi, wh) + Dot(wo, wh) / etap);
                    Float dwm_dwi = AbsDot(wi, wh) / denom;
                    Float pdfTrans = ggx.PDF(wo, wh) * dwm_dwi;
                    specTransPdf = pdfTrans * tsr;
                }
            }
            if (subsurface > 0) {
                Float pdfDiff = CosineHemispherePDF(AbsCosTheta(wi));
                diffTransPdf = pdfDiff * dt;
            }
            return specTransPdf + diffTransPdf;
        }
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        return BRDF_PDF(wo, wi, sampleFlags);
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "DisneyBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        BxDFFlags flags = (BxDFFlags::Reflection | BxDFFlags::Specular |
                           BxDFFlags::GlossyReflection | BxDFFlags::GlossyTransmission);
        return flags | (BxDFFlags::DiffuseReflection | BxDFFlags::DiffuseTransmission);
    }

  private:
    SampledSpectrum color;
    Float eta;
    bool twoSided;
    bool isSpecular;
    Float metallic, subsurface, specular, roughness, specularTint, anisotropic, sheen,
        sheenTint, clearcoat, clearcoatGloss, transmission;
    Float Lum;
    TrowbridgeReitzDistribution ggx;
};
#endif

// DiffuseBxDF Definition
class DiffuseBxDF {
  public:
    // DiffuseBxDF Public Methods
    DiffuseBxDF() = default;
    PBRT_CPU_GPU
    DiffuseBxDF(SampledSpectrum R) : R(R) {}

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        if (!SameHemisphere(wo, wi))
            return SampledSpectrum(0.f);
        return R * InvPi;
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            return {};
        // Sample cosine-weighted hemisphere to compute _wi_ and _pdf_
        Vector3f wi = SampleCosineHemisphere(u);
        if (wo.z < 0)
            wi.z *= -1;
        Float pdf = CosineHemispherePDF(AbsCosTheta(wi));

        return BSDFSample(R * InvPi, wi, pdf, BxDFFlags::DiffuseReflection);
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection) || !SameHemisphere(wo, wi))
            return 0;
        return CosineHemispherePDF(AbsCosTheta(wi));
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "DiffuseBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return R ? BxDFFlags::DiffuseReflection : BxDFFlags::Unset;
    }

  private:
    SampledSpectrum R;
};

// DiffuseTransmissionBxDF Definition
class DiffuseTransmissionBxDF {
  public:
    // DiffuseTransmissionBxDF Public Methods
    DiffuseTransmissionBxDF() = default;
    PBRT_CPU_GPU
    DiffuseTransmissionBxDF(SampledSpectrum R, SampledSpectrum T) : R(R), T(T) {}

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        return SameHemisphere(wo, wi) ? (R * InvPi) : (T * InvPi);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        // Compute reflection and transmission probabilities for diffuse BSDF
        Float pr = R.MaxComponentValue(), pt = T.MaxComponentValue();
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            pr = 0;
        if (!(sampleFlags & BxDFReflTransFlags::Transmission))
            pt = 0;
        if (pr == 0 && pt == 0)
            return {};

        // Randomly sample diffuse BSDF reflection or transmission
        if (uc < pr / (pr + pt)) {
            // Sample diffuse BSDF reflection
            Vector3f wi = SampleCosineHemisphere(u);
            if (wo.z < 0)
                wi.z *= -1;
            Float pdf = CosineHemispherePDF(AbsCosTheta(wi)) * pr / (pr + pt);
            return BSDFSample(f(wo, wi, mode), wi, pdf, BxDFFlags::DiffuseReflection);

        } else {
            // Sample diffuse BSDF transmission
            Vector3f wi = SampleCosineHemisphere(u);
            if (wo.z > 0)
                wi.z *= -1;
            Float pdf = CosineHemispherePDF(AbsCosTheta(wi)) * pt / (pr + pt);
            return BSDFSample(f(wo, wi, mode), wi, pdf, BxDFFlags::DiffuseTransmission);
        }
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        // Compute reflection and transmission probabilities for diffuse BSDF
        Float pr = R.MaxComponentValue(), pt = T.MaxComponentValue();
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            pr = 0;
        if (!(sampleFlags & BxDFReflTransFlags::Transmission))
            pt = 0;
        if (pr == 0 && pt == 0)
            return {};

        if (SameHemisphere(wo, wi))
            return pr / (pr + pt) * CosineHemispherePDF(AbsCosTheta(wi));
        else
            return pt / (pr + pt) * CosineHemispherePDF(AbsCosTheta(wi));
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "DiffuseTransmissionBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return ((R ? BxDFFlags::DiffuseReflection : BxDFFlags::Unset) |
                (T ? BxDFFlags::DiffuseTransmission : BxDFFlags::Unset));
    }

  private:
    // DiffuseTransmissionBxDF Private Members
    SampledSpectrum R, T;
};

// DielectricBxDF Definition
class DielectricBxDF {
  public:
    // DielectricBxDF Public Methods
    DielectricBxDF() = default;
    PBRT_CPU_GPU
    DielectricBxDF(Float eta, TrowbridgeReitzDistribution mfDistrib)
        : eta(eta), mfDistrib(mfDistrib) {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        BxDFFlags flags = (eta == 1) ? BxDFFlags::Transmission
                                     : (BxDFFlags::Reflection | BxDFFlags::Transmission);
        return flags |
               (mfDistrib.EffectivelySmooth() ? BxDFFlags::Specular : BxDFFlags::Glossy);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const;

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const;
    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const;

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "DielectricBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() { mfDistrib.Regularize(); }

  private:
    // DielectricBxDF Private Members
    Float eta;
    TrowbridgeReitzDistribution mfDistrib;
};

// ThinDielectricBxDF Definition
class ThinDielectricBxDF {
  public:
    // ThinDielectricBxDF Public Methods
    ThinDielectricBxDF() = default;
    PBRT_CPU_GPU
    ThinDielectricBxDF(Float eta) : eta(eta) {}

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        return SampledSpectrum(0);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float uc, Point2f u,
                                        TransportMode mode,
                                        BxDFReflTransFlags sampleFlags) const {
        Float R = FrDielectric(AbsCosTheta(wo), eta), T = 1 - R;
        // Compute _R_ and _T_ accounting for scattering between interfaces
        if (R < 1) {
            R += Sqr(T) * R / (1 - Sqr(R));
            T = 1 - R;
        }

        // Compute probabilities _pr_ and _pt_ for sampling reflection and transmission
        Float pr = R, pt = T;
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            pr = 0;
        if (!(sampleFlags & BxDFReflTransFlags::Transmission))
            pt = 0;
        if (pr == 0 && pt == 0)
            return {};

        if (uc < pr / (pr + pt)) {
            // Sample perfect specular dielectric BRDF
            Vector3f wi(-wo.x, -wo.y, wo.z);
            SampledSpectrum fr(R / AbsCosTheta(wi));
            return BSDFSample(fr, wi, pr / (pr + pt), BxDFFlags::SpecularReflection);

        } else {
            // Sample perfect specular transmission at thin dielectric interface
            Vector3f wi = -wo;
            SampledSpectrum ft(T / AbsCosTheta(wi));
            return BSDFSample(ft, wi, pt / (pr + pt), BxDFFlags::SpecularTransmission);
        }
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const {
        return 0;
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "ThinDielectricBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() { /* TODO */
    }

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return (BxDFFlags::Reflection | BxDFFlags::Transmission | BxDFFlags::Specular);
    }

  private:
    Float eta;
};

#if defined(PBRT_WITH_OSL)

// TransparentBxDF Definition
// Delta transmission BSDF for the OSL pbrt_transparent() closure: light passes
// through the surface unattenuated toward the mirror direction of wo. The color
// weight is applied externally by OSLBxDF.
class TransparentBxDF {
  public:
    TransparentBxDF() = default;

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        // Delta distribution: f() is zero everywhere except along -wo
        return SampledSpectrum(0.f);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        // Transparent doesn't reflect; it only transmits toward -wo
        if (!(sampleFlags & BxDFReflTransFlags::Transmission))
            return {};
        Vector3f wi = -wo;
        SampledSpectrum ft(1.f / AbsCosTheta(wi));
        return BSDFSample(ft, wi, 1.f, BxDFFlags::SpecularTransmission);
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        // Deterministic direction: only the mirror of wo has non-zero pdf
        return Dot(wo, wi) < 0.f ? 1.f : 0.f;
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "TransparentBxDF"; }

    std::string ToString() const { return "[ TransparentBxDF ]"; }

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const { return BxDFFlags::SpecularTransmission; }
};

#endif  // PBRT_WITH_OSL

#if defined(PBRT_WITH_UNDERWATER)

// TODO-UNDER_WATER: Properly implement the Snell Window.
// Class not yet used

// WaterSurfaceBxDF Definition
class WaterSurfaceBxDF {
  public:
    // PBRT Standard BxDF Interface
    WaterSurfaceBxDF() = default;

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        // Specular materials (mirrors/clear glass) have no scattering value
        // for arbitrary directions. They are Dirac Deltas.
        return SampledSpectrum(0.f);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float uc, Point2f u,
                                        TransportMode mode,
                                        BxDFReflTransFlags sampleFlags) const {
        // We assume we are underwater looking up.
        // n1 (Water) = 1.333, n2 (Air) = 1.0
        const Float n1 = 1.333f;
        const Float n2 = 1.0f;

        // Snell's Law for critical angle: n1 * sin(theta_c) = n2 * sin(90)
        // sin(theta_c) = n2 / n1
        // sin^2(theta_c) = (n2 / n1)^2
        const Float sinCrit = n2 / n1;
        const Float sin2Crit = sinCrit * sinCrit;

        // In local frame, Normal is (0,0,1). Sin2Theta is helper for 1 - cos^2
        Float sin2Theta = Sin2Theta(wo);

        Vector3f wi;

        // Check for Total Internal Reflection (TIR)
        if (sin2Theta >= sin2Crit) {
            // --- PERFECT MIRROR ---
            // Reflect wo about the normal (0,0,1)
            wi = Vector3f(-wo.x, -wo.y, wo.z);
            return BSDFSample(SampledSpectrum(1.f), wi, 1.f, BxDFFlags::SpecularReflection);
        } else {
            // --- SNELL WINDOW (Passthrough) ---
            wi = -wo;
            return BSDFSample(SampledSpectrum(1.f), wi, 1.f, BxDFFlags::SpecularTransmission);
        }
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const {
        return 0;
    }

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        // This material can be both reflection and transmission depending on angle
        return BxDFFlags::SpecularReflection | BxDFFlags::SpecularTransmission;
    }

    std::string ToString() const { return "WaterSurfaceBxDF"; }
};
#endif // PBRT_WITH_UNDERWATER

// ConductorBxDF Definition
class ConductorBxDF {
  public:
    // ConductorBxDF Public Methods
    ConductorBxDF() = default;
    PBRT_CPU_GPU
    ConductorBxDF(const TrowbridgeReitzDistribution &mfDistrib, SampledSpectrum eta,
                  SampledSpectrum k)
        : mfDistrib(mfDistrib), eta(eta), k(k) {}

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return mfDistrib.EffectivelySmooth() ? BxDFFlags::SpecularReflection
                                             : BxDFFlags::GlossyReflection;
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            return {};
        if (mfDistrib.EffectivelySmooth()) {
            // Sample perfect specular conductor BRDF
            Vector3f wi(-wo.x, -wo.y, wo.z);
            SampledSpectrum f = FrComplex(AbsCosTheta(wi), eta, k) / AbsCosTheta(wi);
            return BSDFSample(f, wi, 1, BxDFFlags::SpecularReflection);
        }
        // Sample rough conductor BRDF
        // Sample microfacet normal $\wm$ and reflected direction $\wi$
        if (wo.z == 0)
            return {};
        Vector3f wm = mfDistrib.Sample_wm(wo, u);
        Vector3f wi = Reflect(wo, wm);
        if (!SameHemisphere(wo, wi))
            return {};

        // Compute PDF of _wi_ for microfacet reflection
        Float pdf = mfDistrib.PDF(wo, wm) / (4 * AbsDot(wo, wm));

        Float cosTheta_o = AbsCosTheta(wo), cosTheta_i = AbsCosTheta(wi);
        if (cosTheta_i == 0 || cosTheta_o == 0)
            return {};
        // Evaluate Fresnel factor _F_ for conductor BRDF
        SampledSpectrum F = FrComplex(AbsDot(wo, wm), eta, k);

        SampledSpectrum f =
            mfDistrib.D(wm) * F * mfDistrib.G(wo, wi) / (4 * cosTheta_i * cosTheta_o);
        return BSDFSample(f, wi, pdf, BxDFFlags::GlossyReflection);
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        if (!SameHemisphere(wo, wi))
            return {};
        if (mfDistrib.EffectivelySmooth())
            return {};
        // Evaluate rough conductor BRDF
        // Compute cosines and $\wm$ for conductor BRDF
        Float cosTheta_o = AbsCosTheta(wo), cosTheta_i = AbsCosTheta(wi);
        if (cosTheta_i == 0 || cosTheta_o == 0)
            return {};
        Vector3f wm = wi + wo;
        if (LengthSquared(wm) == 0)
            return {};
        wm = Normalize(wm);

        // Evaluate Fresnel factor _F_ for conductor BRDF
        SampledSpectrum F = FrComplex(AbsDot(wo, wm), eta, k);

        return mfDistrib.D(wm) * F * mfDistrib.G(wo, wi) / (4 * cosTheta_i * cosTheta_o);
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            return 0;
        if (!SameHemisphere(wo, wi))
            return 0;
        if (mfDistrib.EffectivelySmooth())
            return 0;
        // Evaluate sampling PDF of rough conductor BRDF
        Vector3f wm = wo + wi;
        CHECK_RARE(1e-5f, LengthSquared(wm) == 0);
        if (LengthSquared(wm) == 0)
            return 0;
        wm = FaceForward(Normalize(wm), Normal3f(0, 0, 1));
        return mfDistrib.PDF(wo, wm) / (4 * AbsDot(wo, wm));
    }

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "ConductorBxDF"; }
    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() { mfDistrib.Regularize(); }

  private:
    // ConductorBxDF Private Members
    TrowbridgeReitzDistribution mfDistrib;
    SampledSpectrum eta, k;
};

// TopOrBottomBxDF Definition
template <typename TopBxDF, typename BottomBxDF>
class TopOrBottomBxDF {
  public:
    // TopOrBottomBxDF Public Methods
    TopOrBottomBxDF() = default;
    PBRT_CPU_GPU
    TopOrBottomBxDF &operator=(const TopBxDF *t) {
        top = t;
        bottom = nullptr;
        return *this;
    }
    PBRT_CPU_GPU
    TopOrBottomBxDF &operator=(const BottomBxDF *b) {
        bottom = b;
        top = nullptr;
        return *this;
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        return top ? top->f(wo, wi, mode) : bottom->f(wo, wi, mode);
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        return top ? top->Sample_f(wo, uc, u, mode, sampleFlags)
                   : bottom->Sample_f(wo, uc, u, mode, sampleFlags);
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        return top ? top->PDF(wo, wi, mode, sampleFlags)
                   : bottom->PDF(wo, wi, mode, sampleFlags);
    }

    PBRT_CPU_GPU
    BxDFFlags Flags() const { return top ? top->Flags() : bottom->Flags(); }

  private:
    const TopBxDF *top = nullptr;
    const BottomBxDF *bottom = nullptr;
};

// LayeredBxDF Definition
template <typename TopBxDF, typename BottomBxDF, bool twoSided>
class LayeredBxDF {
  public:
    // LayeredBxDF Public Methods
    LayeredBxDF() = default;
    PBRT_CPU_GPU
    LayeredBxDF(TopBxDF top, BottomBxDF bottom, Float thickness,
                const SampledSpectrum &albedo, Float g, int maxDepth, int nSamples)
        : top(top),
          bottom(bottom),
          thickness(std::max(thickness, std::numeric_limits<Float>::min())),
          g(g),
          albedo(albedo),
          maxDepth(maxDepth),
          nSamples(nSamples) {}

    std::string ToString() const;

    PBRT_CPU_GPU
    void Regularize() {
        top.Regularize();
        bottom.Regularize();
    }

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        BxDFFlags topFlags = top.Flags(), bottomFlags = bottom.Flags();
        CHECK(IsTransmissive(topFlags) ||
              IsTransmissive(bottomFlags));  // otherwise, why bother?

        BxDFFlags flags = BxDFFlags::Reflection;
        if (IsSpecular(topFlags))
            flags = flags | BxDFFlags::Specular;

        if (IsDiffuse(topFlags) || IsDiffuse(bottomFlags) || albedo)
            flags = flags | BxDFFlags::Diffuse;
        else if (IsGlossy(topFlags) || IsGlossy(bottomFlags))
            flags = flags | BxDFFlags::Glossy;

        if (IsTransmissive(topFlags) && IsTransmissive(bottomFlags))
            flags = flags | BxDFFlags::Transmission;

        return flags;
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        SampledSpectrum f(0.);
        // Estimate _LayeredBxDF_ value _f_ using random sampling
        // Set _wo_ and _wi_ for layered BSDF evaluation
        if (twoSided && wo.z < 0) {
            wo = -wo;
            wi = -wi;
        }

        // Determine entrance interface for layered BSDF
        TopOrBottomBxDF<TopBxDF, BottomBxDF> enterInterface;
        bool enteredTop = twoSided || wo.z > 0;
        if (enteredTop)
            enterInterface = &top;
        else
            enterInterface = &bottom;

        // Determine exit interface and exit $z$ for layered BSDF
        TopOrBottomBxDF<TopBxDF, BottomBxDF> exitInterface, nonExitInterface;
        if (SameHemisphere(wo, wi) ^ enteredTop) {
            exitInterface = &bottom;
            nonExitInterface = &top;
        } else {
            exitInterface = &top;
            nonExitInterface = &bottom;
        }
        Float exitZ = (SameHemisphere(wo, wi) ^ enteredTop) ? 0 : thickness;

        // Account for reflection at the entrance interface
        if (SameHemisphere(wo, wi))
            f = nSamples * enterInterface.f(wo, wi, mode);

        // Declare _RNG_ for layered BSDF evaluation
        RNG rng(Hash(GetOptions().seed, wo), Hash(wi));
        auto r = [&rng]() {
            return std::min<Float>(rng.Uniform<Float>(), OneMinusEpsilon);
        };

        for (int s = 0; s < nSamples; ++s) {
            // Sample random walk through layers to estimate BSDF value
            // Sample transmission direction through entrance interface
            Float uc = r();
            pstd::optional<BSDFSample> wos = enterInterface.Sample_f(
                wo, uc, Point2f(r(), r()), mode, BxDFReflTransFlags::Transmission);
            if (!wos || !wos->f || wos->pdf == 0 || wos->wi.z == 0)
                continue;

            // Sample BSDF for virtual light from _wi_
            uc = r();
            pstd::optional<BSDFSample> wis = exitInterface.Sample_f(
                wi, uc, Point2f(r(), r()), !mode, BxDFReflTransFlags::Transmission);
            if (!wis || !wis->f || wis->pdf == 0 || wis->wi.z == 0)
                continue;

            // Declare state for random walk through BSDF layers
            SampledSpectrum beta = wos->f * AbsCosTheta(wos->wi) / wos->pdf;
            Float z = enteredTop ? thickness : 0;
            Vector3f w = wos->wi;
            HGPhaseFunction phase(g);

            for (int depth = 0; depth < maxDepth; ++depth) {
                // Sample next event for layered BSDF evaluation random walk
                PBRT_DBG("beta: %f %f %f %f, w: %f %f %f, f: %f %f %f %f\n", beta[0],
                         beta[1], beta[2], beta[3], w.x, w.y, w.z, f[0], f[1], f[2],
                         f[3]);
                // Possibly terminate layered BSDF random walk with Russian roulette
                if (depth > 3 && beta.MaxComponentValue() < 0.25f) {
                    Float q = std::max<Float>(0, 1 - beta.MaxComponentValue());
                    if (r() < q)
                        break;
                    beta /= 1 - q;
                    PBRT_DBG("After RR with q = %f, beta: %f %f %f %f\n", q, beta[0],
                             beta[1], beta[2], beta[3]);
                }

                // Account for media between layers and possibly scatter
                if (!albedo) {
                    // Advance to next layer boundary and update _beta_ for transmittance
                    z = (z == thickness) ? 0 : thickness;
                    beta *= Tr(thickness, w);

                } else {
                    // Sample medium scattering for layered BSDF evaluation
                    Float sigma_t = 1;
                    Float dz = SampleExponential(r(), sigma_t / std::abs(w.z));
                    Float zp = w.z > 0 ? (z + dz) : (z - dz);
                    DCHECK_RARE(1e-5, z == zp);
                    if (z == zp)
                        continue;
                    if (0 < zp && zp < thickness) {
                        // Handle scattering event in layered BSDF medium
                        // Account for scattering through _exitInterface_ using _wis_
                        Float wt = 1;
                        if (!IsSpecular(exitInterface.Flags()))
                            wt = PowerHeuristic(1, wis->pdf, 1, phase.PDF(-w, -wis->wi));
                        f += beta * albedo * phase.p(-w, -wis->wi) * wt *
                             Tr(zp - exitZ, wis->wi) * wis->f / wis->pdf;

                        // Sample phase function and update layered path state
                        Point2f u{r(), r()};
                        pstd::optional<PhaseFunctionSample> ps = phase.Sample_p(-w, u);
                        if (!ps || ps->pdf == 0 || ps->wi.z == 0)
                            continue;
                        beta *= albedo * ps->p / ps->pdf;
                        w = ps->wi;
                        z = zp;

                        // Possibly account for scattering through _exitInterface_
                        if (((z < exitZ && w.z > 0) || (z > exitZ && w.z < 0)) &&
                            !IsSpecular(exitInterface.Flags())) {
                            // Account for scattering through _exitInterface_
                            SampledSpectrum fExit = exitInterface.f(-w, wi, mode);
                            if (fExit) {
                                Float exitPDF = exitInterface.PDF(
                                    //-w, wi, mode, BxDFReflTransFlags::Transmission);
                                    wi, -w, !mode, BxDFReflTransFlags::Transmission); //#551
                                Float wt = PowerHeuristic(1, ps->pdf, 1, exitPDF);
                                f += beta * Tr(zp - exitZ, ps->wi) * fExit * wt;
                            }
                        }

                        continue;
                    }
                    z = Clamp(zp, 0, thickness);
                }

                // Account for scattering at appropriate interface
                if (z == exitZ) {
                    // Account for reflection at _exitInterface_
                    Float uc = r();
                    pstd::optional<BSDFSample> bs = exitInterface.Sample_f(
                        -w, uc, Point2f(r(), r()), mode, BxDFReflTransFlags::Reflection);
                    if (!bs || !bs->f || bs->pdf == 0 || bs->wi.z == 0)
                        break;
                    beta *= bs->f * AbsCosTheta(bs->wi) / bs->pdf;
                    w = bs->wi;

                } else {
                    // Account for scattering at _nonExitInterface_
                    if (!IsSpecular(nonExitInterface.Flags())) {
                        // Add NEE contribution along presampled _wis_ direction
                        Float wt = 1;
                        if (!IsSpecular(exitInterface.Flags()))
                            wt = PowerHeuristic(1, wis->pdf, 1,
                                                nonExitInterface.PDF(-w, -wis->wi, mode));
                        f += beta * nonExitInterface.f(-w, -wis->wi, mode) *
                             AbsCosTheta(wis->wi) * wt * Tr(thickness, wis->wi) * wis->f /
                             wis->pdf;
                    }
                    // Sample new direction using BSDF at _nonExitInterface_
                    Float uc = r();
                    Point2f u(r(), r());
                    pstd::optional<BSDFSample> bs = nonExitInterface.Sample_f(
                        -w, uc, u, mode, BxDFReflTransFlags::Reflection);
                    if (!bs || !bs->f || bs->pdf == 0 || bs->wi.z == 0)
                        break;
                    beta *= bs->f * AbsCosTheta(bs->wi) / bs->pdf;
                    w = bs->wi;

                    if (!IsSpecular(exitInterface.Flags())) {
                        // Add NEE contribution along direction from BSDF sample
                        SampledSpectrum fExit = exitInterface.f(-w, wi, mode);
                        if (fExit) {
                            Float wt = 1;
                            if (!IsSpecular(nonExitInterface.Flags())) {
                                Float exitPDF = exitInterface.PDF(
                                    wi, -w, !mode, BxDFReflTransFlags::Transmission); //#551
                                    //-w, wi, mode, BxDFReflTransFlags::Transmission);
                                wt = PowerHeuristic(1, bs->pdf, 1, exitPDF);
                            }
                            f += beta * Tr(thickness, bs->wi) * fExit * wt;
                        }
                    }
                }
            }
        }

        return f / nSamples;
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(
        Vector3f wo, Float uc, Point2f u, TransportMode mode,
        BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        CHECK(sampleFlags == BxDFReflTransFlags::All);  // for now
        // Set _wo_ for layered BSDF sampling
        bool flipWi = false;
        if (twoSided && wo.z < 0) {
            wo = -wo;
            flipWi = true;
        }

        // Sample BSDF at entrance interface to get initial direction _w_
        bool enteredTop = twoSided || wo.z > 0;
        pstd::optional<BSDFSample> bs =
            enteredTop ? top.Sample_f(wo, uc, u, mode) : bottom.Sample_f(wo, uc, u, mode);
        if (!bs || !bs->f || bs->pdf == 0 || bs->wi.z == 0)
            return {};
        if (bs->IsReflection()) {
            if (flipWi)
                bs->wi = -bs->wi;
            bs->pdfIsProportional = true;
            return bs;
        }
        Vector3f w = bs->wi;
        bool specularPath = bs->IsSpecular();

        // Declare _RNG_ for layered BSDF sampling
        RNG rng(Hash(GetOptions().seed, wo), Hash(uc, u));
        auto r = [&rng]() {
            return std::min<Float>(rng.Uniform<Float>(), OneMinusEpsilon);
        };

        // Declare common variables for layered BSDF sampling
        SampledSpectrum f = bs->f * AbsCosTheta(bs->wi);
        Float pdf = bs->pdf;
        Float z = enteredTop ? thickness : 0;
        HGPhaseFunction phase(g);

        for (int depth = 0; depth < maxDepth; ++depth) {
            // Follow random walk through layers to sample layered BSDF
            // Possibly terminate layered BSDF sampling with Russian Roulette
            Float rrBeta = f.MaxComponentValue() / pdf;
            if (depth > 3 && rrBeta < 0.25f) {
                Float q = std::max<Float>(0, 1 - rrBeta);
                if (r() < q)
                    return {};
                pdf *= 1 - q;
            }
            if (w.z == 0)
                return {};

            if (albedo) {
                // Sample potential scattering event in layered medium
                Float sigma_t = 1;
                Float dz = SampleExponential(r(), sigma_t / AbsCosTheta(w));
                Float zp = w.z > 0 ? (z + dz) : (z - dz);
                CHECK_RARE(1e-5, zp == z);
                if (zp == z)
                    return {};
                if (0 < zp && zp < thickness) {
                    // Update path state for valid scattering event between interfaces
                    pstd::optional<PhaseFunctionSample> ps =
                        phase.Sample_p(-w, Point2f(r(), r()));
                    if (!ps || ps->pdf == 0 || ps->wi.z == 0)
                        return {};
                    f *= albedo * ps->p;
                    pdf *= ps->pdf;
                    specularPath = false;
                    w = ps->wi;
                    z = zp;

                    continue;
                }
                z = Clamp(zp, 0, thickness);
                if (z == 0)
                    DCHECK_LT(w.z, 0);
                else
                    DCHECK_GT(w.z, 0);

            } else {
                // Advance to the other layer interface
                z = (z == thickness) ? 0 : thickness;
                f *= Tr(thickness, w);
            }
            // Initialize _interface_ for current interface surface
#ifdef interface  // That's enough out of you, Windows.
#undef interface
#endif
            TopOrBottomBxDF<TopBxDF, BottomBxDF> interface;
            if (z == 0)
                interface = &bottom;
            else
                interface = &top;

            // Sample interface BSDF to determine new path direction
            Float uc = r();
            Point2f u(r(), r());
            pstd::optional<BSDFSample> bs = interface.Sample_f(-w, uc, u, mode);
            if (!bs || !bs->f || bs->pdf == 0 || bs->wi.z == 0)
                return {};
            f *= bs->f;
            pdf *= bs->pdf;
            specularPath &= bs->IsSpecular();
            w = bs->wi;

            // Return _BSDFSample_ if path has left the layers
            if (bs->IsTransmission()) {
                BxDFFlags flags = SameHemisphere(wo, w) ? BxDFFlags::Reflection
                                                        : BxDFFlags::Transmission;
                flags |= specularPath ? BxDFFlags::Specular : BxDFFlags::Glossy;
                if (flipWi)
                    w = -w;
                return BSDFSample(f, w, pdf, flags, 1.f, true);
            }

            // Scale _f_ by cosine term after scattering at the interface
            f *= AbsCosTheta(bs->wi);
        }
        return {};
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        CHECK(sampleFlags == BxDFReflTransFlags::All);  // for now
        // Set _wo_ and _wi_ for layered BSDF evaluation
        if (twoSided && wo.z < 0) {
            wo = -wo;
            wi = -wi;
        }

        // Declare _RNG_ for layered PDF evaluation
        RNG rng(Hash(GetOptions().seed, wi), Hash(wo));
        auto r = [&rng]() {
            return std::min<Float>(rng.Uniform<Float>(), OneMinusEpsilon);
        };

        // Update _pdfSum_ for reflection at the entrance layer
        bool enteredTop = twoSided || wo.z > 0;
        Float pdfSum = 0;
        if (SameHemisphere(wo, wi)) {
            auto reflFlag = BxDFReflTransFlags::Reflection;
            pdfSum += enteredTop ? nSamples * top.PDF(wo, wi, mode, reflFlag)
                                 : nSamples * bottom.PDF(wo, wi, mode, reflFlag);
        }

        for (int s = 0; s < nSamples; ++s) {
            // Evaluate layered BSDF PDF sample
            if (SameHemisphere(wo, wi)) {
                // Evaluate TRT term for PDF estimate
                TopOrBottomBxDF<TopBxDF, BottomBxDF> rInterface, tInterface;
                if (enteredTop) {
                    rInterface = &bottom;
                    tInterface = &top;
                } else {
                    rInterface = &top;
                    tInterface = &bottom;
                }
                // Sample _tInterface_ to get direction into the layers
                auto trans = BxDFReflTransFlags::Transmission;
                pstd::optional<BSDFSample> wos, wis;
                wos = tInterface.Sample_f(wo, r(), {r(), r()}, mode, trans);
                wis = tInterface.Sample_f(wi, r(), {r(), r()}, !mode, trans);

                // Update _pdfSum_ accounting for TRT scattering events
                if (wos && wos->f && wos->pdf > 0 && wis && wis->f && wis->pdf > 0) {
                    if (!IsNonSpecular(tInterface.Flags()))
                        pdfSum += rInterface.PDF(-wos->wi, -wis->wi, mode);
                    else {
                        // Use multiple importance sampling to estimate PDF product
                        pstd::optional<BSDFSample> rs =
                            rInterface.Sample_f(-wos->wi, r(), {r(), r()}, mode);
                        if (rs && rs->f && rs->pdf > 0) {
                            if (!IsNonSpecular(rInterface.Flags()))
                                pdfSum += tInterface.PDF(-rs->wi, wi, mode);
                            else {
                                // Compute MIS-weighted estimate of Equation
                                // (\ref{eq:pdf-triple-canceled-one})
                                Float rPDF = rInterface.PDF(-wos->wi, -wis->wi, mode);
                                Float wt = PowerHeuristic(1, wis->pdf, 1, rPDF);
                                pdfSum += wt * rPDF;

                                Float tPDF = tInterface.PDF(-rs->wi, wi, mode);
                                wt = PowerHeuristic(1, rs->pdf, 1, tPDF);
                                pdfSum += wt * tPDF;
                            }
                        }
                    }
                }

            } else {
                // Evaluate TT term for PDF estimate
                TopOrBottomBxDF<TopBxDF, BottomBxDF> toInterface, tiInterface;
                if (enteredTop) {
                    toInterface = &top;
                    tiInterface = &bottom;
                } else {
                    toInterface = &bottom;
                    tiInterface = &top;
                }

                Float uc = r();
                Point2f u(r(), r());
                pstd::optional<BSDFSample> wos = toInterface.Sample_f(wo, uc, u, mode);
                if (!wos || !wos->f || wos->pdf == 0 || wos->wi.z == 0 ||
                    wos->IsReflection())
                    continue;

                uc = r();
                u = Point2f(r(), r());
                pstd::optional<BSDFSample> wis = tiInterface.Sample_f(wi, uc, u, !mode);
                if (!wis || !wis->f || wis->pdf == 0 || wis->wi.z == 0 ||
                    wis->IsReflection())
                    continue;

                if (IsSpecular(toInterface.Flags()))
                    pdfSum += tiInterface.PDF(-wos->wi, wi, mode);
                else if (IsSpecular(tiInterface.Flags()))
                    pdfSum += toInterface.PDF(wo, -wis->wi, mode);
                else
                    pdfSum += (toInterface.PDF(wo, -wis->wi, mode) +
                               tiInterface.PDF(-wos->wi, wi, mode)) /
                              2;
            }
        }
        // Return mixture of PDF estimate and constant PDF
        return Lerp(0.9f, 1 / (4 * Pi), pdfSum / nSamples);
    }

  private:
    // LayeredBxDF Private Methods
    PBRT_CPU_GPU
    static Float Tr(Float dz, Vector3f w) {
        if (std::abs(dz) <= std::numeric_limits<Float>::min())
            return 1;
        return FastExp(-std::abs(dz / w.z));
    }

    // LayeredBxDF Private Members
    TopBxDF top;
    BottomBxDF bottom;
    Float thickness, g;
    SampledSpectrum albedo;
    int maxDepth, nSamples;
};

// CoatedDiffuseBxDF Definition
class CoatedDiffuseBxDF : public LayeredBxDF<DielectricBxDF, DiffuseBxDF, true> {
  public:
    // CoatedDiffuseBxDF Public Methods
    using LayeredBxDF::LayeredBxDF;
    PBRT_CPU_GPU
    static constexpr const char *Name() { return "CoatedDiffuseBxDF"; }
};

// CoatedConductorBxDF Definition
class CoatedConductorBxDF : public LayeredBxDF<DielectricBxDF, ConductorBxDF, true> {
  public:
    // CoatedConductorBxDF Public Methods
    PBRT_CPU_GPU
    static constexpr const char *Name() { return "CoatedConductorBxDF"; }
    using LayeredBxDF::LayeredBxDF;
};

// HairBxDF Definition
class HairBxDF {
  public:
    // HairBxDF Public Methods
    HairBxDF() = default;
    PBRT_CPU_GPU
    HairBxDF(Float h, Float eta, const SampledSpectrum &sigma_a, Float beta_m,
             Float beta_n, Float alpha);
    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const;
    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float uc, Point2f u,
                                        TransportMode mode,
                                        BxDFReflTransFlags sampleFlags) const;
    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "HairBxDF"; }
    std::string ToString() const;

    PBRT_CPU_GPU
    BxDFFlags Flags() const { return BxDFFlags::GlossyReflection; }

    PBRT_CPU_GPU
    static RGBUnboundedSpectrum SigmaAFromConcentration(Float ce, Float cp);
    PBRT_CPU_GPU
    static SampledSpectrum SigmaAFromReflectance(const SampledSpectrum &c, Float beta_n,
                                                 const SampledWavelengths &lambda);

  private:
    // HairBxDF Constants
    static constexpr int pMax = 3;

    // HairBxDF Private Methods
    PBRT_CPU_GPU static Float Mp(Float cosTheta_i, Float cosTheta_o, Float sinTheta_i,
                                 Float sinTheta_o, Float v) {
        Float a = cosTheta_i * cosTheta_o / v, b = sinTheta_i * sinTheta_o / v;
        Float mp = (v <= .1)
                       ? (FastExp(LogI0(a) - b - 1 / v + 0.6931f + std::log(1 / (2 * v))))
                       : (FastExp(-b) * I0(a)) / (std::sinh(1 / v) * 2 * v);
        DCHECK(!IsInf(mp) && !IsNaN(mp));
        return mp;
    }

    PBRT_CPU_GPU static pstd::array<SampledSpectrum, pMax + 1> Ap(Float cosTheta_o,
                                                                  Float eta, Float h,
                                                                  SampledSpectrum T) {
        pstd::array<SampledSpectrum, pMax + 1> ap;
        // Compute $p=0$ attenuation at initial cylinder intersection
        Float cosGamma_o = SafeSqrt(1 - Sqr(h));
        Float cosTheta = cosTheta_o * cosGamma_o;
        Float f = FrDielectric(cosTheta, eta);
        ap[0] = SampledSpectrum(f);

        // Compute $p=1$ attenuation term
        ap[1] = Sqr(1 - f) * T;

        // Compute attenuation terms up to $p=_pMax_$
        for (int p = 2; p < pMax; ++p)
            ap[p] = ap[p - 1] * T * f;

        // Compute attenuation term accounting for remaining orders of scattering
        if (1 - T * f)
            ap[pMax] = ap[pMax - 1] * f * T / (1 - T * f);

        return ap;
    }

    PBRT_CPU_GPU static inline Float Phi(int p, Float gamma_o, Float gamma_t) {
        return 2 * p * gamma_t - 2 * gamma_o + p * Pi;
    }

    PBRT_CPU_GPU static inline Float Np(Float phi, int p, Float s, Float gamma_o,
                                        Float gamma_t) {
        Float dphi = phi - Phi(p, gamma_o, gamma_t);
        // Remap _dphi_ to $[-\pi,\pi]$
        while (dphi > Pi)
            dphi -= 2 * Pi;
        while (dphi < -Pi)
            dphi += 2 * Pi;

        return TrimmedLogistic(dphi, s, -Pi, Pi);
    }

    PBRT_CPU_GPU
    pstd::array<Float, pMax + 1> ApPDF(Float cosTheta_o) const;

    // HairBxDF Private Members
    Float h, eta;
    SampledSpectrum sigma_a;
    Float beta_m, beta_n;
    Float v[pMax + 1];
    Float s;
    Float sin2kAlpha[pMax], cos2kAlpha[pMax];
};

#if defined(PBRT_WITH_PRINCIPLED)
// PrincipledHairBxDF Definition
class PrincipledHairBxDF {
  public:
    // PrincipledHairBxDF Public Methods
    PrincipledHairBxDF() = default;
    PBRT_CPU_GPU
    PrincipledHairBxDF(Float h, Float eta, const SampledSpectrum &sigma_a, Float roughness,
                       Float radial_roughness, Float aspect_ratio, Float reflection,
                       Float transmission, Float secondary_reflection);
    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const;
    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float uc, Point2f u,
                                         TransportMode mode,
                                         BxDFReflTransFlags sampleFlags) const;
    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "PrincipledHairBxDF"; }
    std::string ToString() const;

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return (transmission > 0 || secondary_reflection > 0)
                    ? (BxDFFlags::GlossyReflection | BxDFFlags::Transmission)
                    : BxDFFlags::GlossyReflection;
    }

  private:
    // PrincipledHairBxDF Constants
    static constexpr int pMax = 3;

    // PrincipledHairBxDF Private Methods
    PBRT_CPU_GPU static Float Mp(Float cosTheta_i, Float cosTheta_o, Float sinTheta_i,
                                  Float sinTheta_o, Float v) {
        Float a = cosTheta_i * cosTheta_o / v, b = sinTheta_i * sinTheta_o / v;
        Float mp = (v <= .1)
                        ? (FastExp(LogI0(a) - b - 1 / v + 0.6931f + std::log(1 / (2 * v))))
                        : (FastExp(-b) * I0(a)) / (std::sinh(1 / v) * 2 * v);
        DCHECK(!IsInf(mp) && !IsNaN(mp));
        return mp;
    }

    PBRT_CPU_GPU static inline Float Phi(int p, Float gamma_o, Float gamma_t) {
        return 2 * p * gamma_t - 2 * gamma_o + p * Pi;
    }

    PBRT_CPU_GPU static inline Float Np(Float phi, int p, Float s, Float gamma_o,
                                        Float gamma_t) {
        Float dphi = phi - Phi(p, gamma_o, gamma_t);
        // Remap _dphi_ to $[-\pi,\pi]$
        while (dphi > Pi)
            dphi -= 2 * Pi;
        while (dphi < -Pi)
            dphi += 2 * Pi;

        return TrimmedLogistic(dphi, s, -Pi, Pi);
    }

    // Effective $h$ after elliptical cross-section scaling.
    PBRT_CPU_GPU Float EffectiveH() const {
        return Clamp(h * aspect_ratio, -1.0f, 1.0f);
    }

    // Compute $\gamma_o$, $\gamma_t$ and transmittance $T$ for the given
    // $\sin\theta_o$ / $\cos\theta_o$. $T$ is attenuated by $\sigma_a$ along
    // the refracted path through the cylinder.
    PBRT_CPU_GPU void ComputeGammaT(Float sinTheta_o, Float cosTheta_o, Float &gamma_o,
                                    Float &gamma_t, SampledSpectrum &T) const {
        gamma_o = SafeASin(EffectiveH());
        Float sinTheta_t = sinTheta_o / eta;
        Float cosTheta_t = SafeSqrt(1 - Sqr(sinTheta_t));
        Float etap = SafeSqrt(Sqr(eta) - Sqr(sinTheta_o)) / cosTheta_o;
        Float sinGamma_t = EffectiveH() / etap;
        Float cosGamma_t = SafeSqrt(1 - Sqr(sinGamma_t));
        gamma_t = SafeASin(sinGamma_t);
        T = Exp(-sigma_a * (2 * cosGamma_t / cosTheta_t));
    }

    // Lobe weights $c_i$ from Fresnel factors and user multipliers.
    // $c_0 = \text{reflection} \cdot F$,
    // $c_1 = \text{transmission} \cdot (1-F)$,
    // $c_2 = \text{secondary\_reflection} \cdot F \cdot (1-F)$.
    // Disabled lobes are zeroed by _sampleFlags_.
    PBRT_CPU_GPU pstd::array<SampledSpectrum, pMax> ComputeLobeWeights(
        Float cosTheta_o, BxDFReflTransFlags sampleFlags) const {
        Float cosGamma_o = SafeSqrt(1 - Sqr(EffectiveH()));
        Float f = FrDielectric(cosTheta_o * cosGamma_o, eta);
        pstd::array<SampledSpectrum, pMax> c;
        c[0] = SampledSpectrum(reflection * f);
        c[1] = SampledSpectrum(transmission * (1 - f));
        c[2] = SampledSpectrum(secondary_reflection * f * (1 - f));
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            c[0] = SampledSpectrum(0.);
        if (!(sampleFlags & BxDFReflTransFlags::Transmission)) {
            c[1] = SampledSpectrum(0.);
            c[2] = SampledSpectrum(0.);
        }
        return c;
    }

    // PrincipledHairBxDF Private Members
    Float h, eta;
    SampledSpectrum sigma_a;
    Float roughness, radial_roughness, aspect_ratio;
    Float reflection, transmission, secondary_reflection;
    Float v;
    Float s;
};
#endif

// MeasuredBxDF Definition
class MeasuredBxDF {
  public:
    // MeasuredBxDF Public Methods
    MeasuredBxDF() = default;
    PBRT_CPU_GPU
    MeasuredBxDF(const MeasuredBxDFData *brdf, const SampledWavelengths &lambda)
        : brdf(brdf), lambda(lambda) {}

    static MeasuredBxDFData *BRDFDataFromFile(const std::string &filename,
                                              Allocator alloc);

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const;

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float uc, Point2f u,
                                        TransportMode mode,
                                        BxDFReflTransFlags sampleFlags) const;
    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const;

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "MeasuredBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    BxDFFlags Flags() const { return (BxDFFlags::Reflection | BxDFFlags::Glossy); }

  private:
    // MeasuredBxDF Private Methods
    PBRT_CPU_GPU
    static Float theta2u(Float theta) { return std::sqrt(theta * (2 / Pi)); }
    PBRT_CPU_GPU
    static Float phi2u(Float phi) { return phi * (1 / (2 * Pi)) + .5f; }

    PBRT_CPU_GPU
    static Float u2theta(Float u) { return Sqr(u) * (Pi / 2.f); }
    PBRT_CPU_GPU
    static Float u2phi(Float u) { return (2.f * u - 1.f) * Pi; }

    // MeasuredBxDF Private Members
    const MeasuredBxDFData *brdf;
    SampledWavelengths lambda;
};

// NormalizedFresnelBxDF Definition
class NormalizedFresnelBxDF {
  public:
    // NormalizedFresnelBxDF Public Methods
    NormalizedFresnelBxDF() = default;
    PBRT_CPU_GPU
    NormalizedFresnelBxDF(Float eta) : eta(eta) {}

    PBRT_CPU_GPU
    BSDFSample Sample_f(Vector3f wo, Float uc, Point2f u, TransportMode mode,
                        BxDFReflTransFlags sampleFlags) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            return {};

        // Cosine-sample the hemisphere, flipping the direction if necessary
        Vector3f wi = SampleCosineHemisphere(u);
        if (wo.z < 0)
            wi.z *= -1;
        return BSDFSample(f(wo, wi, mode), wi, PDF(wo, wi, mode, sampleFlags),
                          BxDFFlags::DiffuseReflection);
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode,
              BxDFReflTransFlags sampleFlags) const {
        if (!(sampleFlags & BxDFReflTransFlags::Reflection))
            return 0;
        return SameHemisphere(wo, wi) ? AbsCosTheta(wi) * InvPi : 0;
    }

    PBRT_CPU_GPU
    void Regularize() {}

    PBRT_CPU_GPU
    static constexpr const char *Name() { return "NormalizedFresnelBxDF"; }

    std::string ToString() const;

    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        return BxDFFlags(BxDFFlags::Reflection | BxDFFlags::Diffuse);
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        if (!SameHemisphere(wo, wi))
            return SampledSpectrum(0.f);
        // Compute $\Sw$ factor for BSSRDF value
        Float c = 1 - 2 * FresnelMoment1(1 / eta);
        SampledSpectrum f((1 - FrDielectric(CosTheta(wi), eta)) / (c * Pi));

        // Update BSSRDF transmission term to account for adjoint light transport
        if (mode == TransportMode::Radiance)
            f *= Sqr(eta);

        return f;
    }

  private:
    Float eta;
};
#if defined(PBRT_WITH_OSL)
// OSLBxDF Definition
class OSLBxDF {
public:
    enum Type { DIFFUSE, DIELECTRIC, CONDUCTOR, TRANSPARENT, EMISSION };

    // Holds the physics engines inline to prevent heap allocations
    struct Component {
        Type type;
        SampledSpectrum weight;
        DiffuseBxDF diffuse;
        DielectricBxDF dielectric;
        ConductorBxDF conductor;
        TransparentBxDF transparent;
        
        PBRT_CPU_GPU
        Component() : type(DIFFUSE), weight(0.f), diffuse(SampledSpectrum(0.f)), 
                      dielectric(1.f, TrowbridgeReitzDistribution(0,0)), 
                      conductor(TrowbridgeReitzDistribution(0,0), SampledSpectrum(1.f), SampledSpectrum(1.f)) {}
    };

    static constexpr int MaxClosures = 8;
    Component closures[MaxClosures];
    int numClosures = 0;

    OSLBxDF() = default;

    PBRT_CPU_GPU 
    static constexpr const char *Name() { return "OSLBxDF"; }
    
    std::string ToString() const { return "[ OSLBxDF ]"; }

    PBRT_CPU_GPU
    void AddDiffuse(const SampledSpectrum& weight, const DiffuseBxDF& bxdf) {
        if (numClosures < MaxClosures) {
            closures[numClosures].type = DIFFUSE;
            closures[numClosures].weight = weight;
            closures[numClosures].diffuse = bxdf;
            numClosures++;
        }
    }
    
    PBRT_CPU_GPU
    void AddDielectric(const SampledSpectrum& weight, const DielectricBxDF& bxdf) {
        if (numClosures < MaxClosures) {
            closures[numClosures].type = DIELECTRIC;
            closures[numClosures].weight = weight;
            closures[numClosures].dielectric = bxdf;
            numClosures++;
        }
    }

    PBRT_CPU_GPU
    void AddConductor(const SampledSpectrum& weight, const ConductorBxDF& bxdf) {
        if (numClosures < MaxClosures) {
            closures[numClosures].type = CONDUCTOR;
            closures[numClosures].weight = weight;
            closures[numClosures].conductor = bxdf;
            numClosures++;
        }
    }

    PBRT_CPU_GPU
    void AddTransparent(const SampledSpectrum& weight) {
        if (numClosures < MaxClosures) {
            closures[numClosures].type = TRANSPARENT;
            closures[numClosures].weight = weight;
            numClosures++;
        }
    }

    PBRT_CPU_GPU
    void AddEmission(const SampledSpectrum& weight) {
        if (numClosures < MaxClosures) {
            closures[numClosures].type = EMISSION;
            closures[numClosures].weight = weight;
            numClosures++;
        }
    }

    // --- Core PBRT Interface Methods ---
    PBRT_CPU_GPU
    BxDFFlags Flags() const {
        BxDFFlags flags = BxDFFlags::Unset;
        for (int i = 0; i < numClosures; ++i) {
            if (closures[i].type == DIFFUSE) flags |= closures[i].diffuse.Flags();
            else if (closures[i].type == DIELECTRIC) flags |= closures[i].dielectric.Flags();
            else if (closures[i].type == CONDUCTOR) flags |= closures[i].conductor.Flags();
            else if (closures[i].type == TRANSPARENT) flags |= closures[i].transparent.Flags();
            else if (closures[i].type == EMISSION && closures[i].weight.Average() > 0.f)
                flags |= BxDFFlags::Emission;
        }
        return flags;
    }

    // Emitted radiance from emission closures. Direction-independent: the
    // weight spectrum is the emitted radiance, summed over components.
    PBRT_CPU_GPU
    SampledSpectrum e(Vector3f wo) const {
        SampledSpectrum result(0.f);
        for (int i = 0; i < numClosures; ++i) {
            if (closures[i].type == EMISSION)
                result += closures[i].weight;
        }
        return result;
    }

    PBRT_CPU_GPU
    void Regularize() {
        for (int i = 0; i < numClosures; ++i) {
            if (closures[i].type == DIFFUSE) closures[i].diffuse.Regularize();
            else if (closures[i].type == DIELECTRIC) closures[i].dielectric.Regularize();
            else if (closures[i].type == CONDUCTOR) closures[i].conductor.Regularize();
            else if (closures[i].type == TRANSPARENT) closures[i].transparent.Regularize();
        }
    }

    PBRT_CPU_GPU
    SampledSpectrum f(Vector3f wo, Vector3f wi, TransportMode mode) const {
        SampledSpectrum result(0.f);
        for (int i = 0; i < numClosures; ++i) {
            SampledSpectrum val(0.f);
            if (closures[i].type == DIFFUSE) val = closures[i].diffuse.f(wo, wi, mode);
            else if (closures[i].type == DIELECTRIC) val = closures[i].dielectric.f(wo, wi, mode);
            else if (closures[i].type == CONDUCTOR) val = closures[i].conductor.f(wo, wi, mode);
            else if (closures[i].type == TRANSPARENT) val = closures[i].transparent.f(wo, wi, mode);
            if (IsNaN(val.MaxComponentValue())) continue;
            result += closures[i].weight * val;
        }
        return result;
    }

    PBRT_CPU_GPU
    Float PDF(Vector3f wo, Vector3f wi, TransportMode mode, BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        if (numClosures == 0) return 0.f;
        Float sumWeights = 0.f;
        Float p[MaxClosures];
        for (int i = 0; i < numClosures; ++i) {
            // Spectral mixture weight: energy (average) of the weight spectrum
            // instead of its peak, so colored closures are selected in
            // proportion to their energy across wavelengths.
            // p[i] = closures[i].weight.MaxComponentValue(); // deactivated
            // Emission closures radiate instead of scattering: keep them out
            // of the mixture so they don't dilute direction sampling.
            p[i] = (closures[i].type == EMISSION) ? 0.f
                                                  : closures[i].weight.Average();
            sumWeights += p[i];
        }
        if (sumWeights == 0.f) return 0.f;

        Float pdf = 0.f;
        for (int i = 0; i < numClosures; ++i) {
            Float val = 0.f;
            if (closures[i].type == DIFFUSE) val = closures[i].diffuse.PDF(wo, wi, mode, sampleFlags);
            else if (closures[i].type == DIELECTRIC) val = closures[i].dielectric.PDF(wo, wi, mode, sampleFlags);
            else if (closures[i].type == CONDUCTOR) val = closures[i].conductor.PDF(wo, wi, mode, sampleFlags);
            else if (closures[i].type == TRANSPARENT) val = closures[i].transparent.PDF(wo, wi, mode, sampleFlags);
            pdf += (p[i] / sumWeights) * val;
        }
        return pdf;
    }

    PBRT_CPU_GPU
    pstd::optional<BSDFSample> Sample_f(Vector3f wo, Float u, Point2f u2, TransportMode mode, BxDFReflTransFlags sampleFlags = BxDFReflTransFlags::All) const {
        if (numClosures == 0) return {};
        
        // 1. Calculate selection probabilities
        Float sumWeights = 0.f;
        Float p[MaxClosures];
        for (int i = 0; i < numClosures; ++i) {
            // Same spectral mixture weights as PDF().
            // p[i] = closures[i].weight.MaxComponentValue(); // deactivated
            // Emission closures contribute radiance, not directions.
            p[i] = (closures[i].type == EMISSION) ? 0.f
                                                  : closures[i].weight.Average();
            sumWeights += p[i];
        }
        if (sumWeights == 0.f) return {};
        for (int i = 0; i < numClosures; ++i) p[i] /= sumWeights;

        // 2. Select a closure based on random float 'u'
        int comp = 0;
        Float sumP = 0.f;
        for (int i = 0; i < numClosures; ++i) {
            sumP += p[i];
            if (u < sumP || i == numClosures - 1) {
                comp = i;
                // Safely remap u for the chosen closure's internal sampling
                if (p[i] > 0.f) {
                    u = Clamp((u - (sumP - p[i])) / p[i], 0.f, 1.f);
                } else {
                    u = 0.5f;  // Safe fallback if precision forces a 0-weight hit
                }
                break;
            }
        }

        // 3. Sample the chosen closure
        pstd::optional<BSDFSample> bs;
        if (closures[comp].type == DIFFUSE) bs = closures[comp].diffuse.Sample_f(wo, u, u2, mode, sampleFlags);
        else if (closures[comp].type == DIELECTRIC) bs = closures[comp].dielectric.Sample_f(wo, u, u2, mode, sampleFlags);
        else if (closures[comp].type == CONDUCTOR) bs = closures[comp].conductor.Sample_f(wo, u, u2, mode, sampleFlags);
        else if (closures[comp].type == TRANSPARENT) bs = closures[comp].transparent.Sample_f(wo, u, u2, mode, sampleFlags);

        if (!bs || !bs->f || bs->pdf == 0.f) return {};
        if (IsNaN(bs->pdf) || bs->pdf <= 0.f)
            return {};
        if (IsNaN(bs->f.MaxComponentValue()))
            return {};

        // 4. Calculate final blended weights
        if (!bs->IsSpecular()) {  // Blurry/Diffuse reflection
            bs->f = f(wo, bs->wi, mode);
            bs->pdf = PDF(wo, bs->wi, mode, sampleFlags);
        } else {                  // Perfect mirror/glass reflection (Delta Distribution)
            bs->f *= closures[comp].weight;
            bs->pdf *= p[comp];
        }
        
        if (IsNaN(bs->pdf) || bs->pdf <= 0.f)
            return {};
        if (IsNaN(bs->f.MaxComponentValue()))
            return {};
        return bs;
    }
};
#endif

PBRT_CPU_GPU inline SampledSpectrum BxDF::f(Vector3f wo, Vector3f wi, TransportMode mode) const {
    auto f = [&](auto ptr) -> SampledSpectrum { return ptr->f(wo, wi, mode); };
    return Dispatch(f);
}

PBRT_CPU_GPU inline pstd::optional<BSDFSample> BxDF::Sample_f(Vector3f wo, Float uc, Point2f u,
                                                 TransportMode mode,
                                                 BxDFReflTransFlags sampleFlags) const {
    auto sample_f = [&](auto ptr) -> pstd::optional<BSDFSample> {
        return ptr->Sample_f(wo, uc, u, mode, sampleFlags);
    };
    return Dispatch(sample_f);
}

PBRT_CPU_GPU inline Float BxDF::PDF(Vector3f wo, Vector3f wi, TransportMode mode,
                       BxDFReflTransFlags sampleFlags) const {
    auto pdf = [&](auto ptr) { return ptr->PDF(wo, wi, mode, sampleFlags); };
    return Dispatch(pdf);
}

PBRT_CPU_GPU inline BxDFFlags BxDF::Flags() const {
    auto flags = [&](auto ptr) { return ptr->Flags(); };
    return Dispatch(flags);
}

PBRT_CPU_GPU inline void BxDF::Regularize() {
    auto regularize = [&](auto ptr) { ptr->Regularize(); };
    return Dispatch(regularize);
}

extern template class LayeredBxDF<DielectricBxDF, DiffuseBxDF, true>;
extern template class LayeredBxDF<DielectricBxDF, ConductorBxDF, true>;

}  // namespace pbrt

#endif  // PBRT_BXDFS_H
