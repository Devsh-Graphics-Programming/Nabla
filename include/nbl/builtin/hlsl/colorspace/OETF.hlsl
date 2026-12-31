
// Copyright (C) 2018-2022 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_COLOR_SPACE_OETF_INCLUDED_
#define _NBL_BUILTIN_HLSL_COLOR_SPACE_OETF_INCLUDED_

//#include <nbl/builtin/hlsl/common.hlsl>
#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/promote.hlsl>
#include <nbl/builtin/hlsl/tgmath.hlsl>
#include <nbl/builtin/hlsl/type_traits.hlsl>
#include <nbl/builtin/hlsl/vector_utils/vector_traits.hlsl>

namespace nbl
{
namespace hlsl
{
namespace colorspace
{
namespace oetf
{

template<typename T>
T identity(NBL_CONST_REF_ARG(T) _linear)
{
    return _linear;
}

template<typename T>
T impl_shared_2_4(NBL_CONST_REF_ARG(T) _linear, typename scalar_type<T>::type vertex)
{
    typedef typename scalar_type<T>::type Val_t;
    typedef conditional_t<is_vector_v<T>, vector<bool, vector_traits<T>::Dimension>, bool> Bool_t;
    Bool_t right = (_linear > promote<T, Val_t>(vertex));
    return mix(_linear * Val_t(12.92), pow(_linear, promote<T, Val_t>(1.0 / 2.4)) * Val_t(1.055) - promote<T, Val_t>(0.055), right);
}

// compatible with scRGB as well
template<typename T>
T sRGB(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    typedef conditional_t<is_vector_v<T>, vector<bool, vector_traits<T>::Dimension>, bool> Bool_t;
    Bool_t negatif = (_linear < promote<T, Val_t>(0.0));
    T absVal = impl_shared_2_4<T>(abs(_linear), Val_t(0.0031308));
    return mix(absVal, -absVal, negatif);
}

// also known as P3-D65
template<typename T>
T Display_P3(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    return impl_shared_2_4<T>(_linear, Val_t(0.0030186));
}

template<typename T>
T DCI_P3_XYZ(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    return pow(_linear / Val_t(52.37), promote<T, Val_t>(1.0 / 2.6));
}

template<typename T>
T SMPTE_170M(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    // ITU specs (and the outlier BT.2020) give different constants for these, but they introduce discontinuities in the mapping
    // because HDR swapchains often employ the RGBA16_SFLOAT format, this would become apparent because its higher precision than 8,10,12 bits
    const Val_t alpha = 1.099296826809443; // 1.099 for all ITU but the BT.2020 12 bit encoding, 1.0993 otherwise
    const T beta = promote<T, Val_t>(0.018053968510808); // 0.0181 for all ITU but the BT.2020 12 bit encoding, 0.18 otherwise
    return mix(_linear * Val_t(4.5), pow(_linear, promote<T, Val_t>(0.45)) * alpha - promote<T, Val_t>(alpha - 1.0), (_linear >= beta));
}

template<typename T>
T SMPTE_ST2084(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    const T m1 = promote<T, Val_t>(0.1593017578125);
    const T m2 = promote<T, Val_t>(78.84375);
    const Val_t c2 = 18.8515625;
    const Val_t c3 = 18.68875;
    const T c1 = promote<T, Val_t>(c3 - c2 + 1.0);

    T L_m1 = pow(_linear, m1);
    return pow((c1 + L_m1 * c2) / (promote<T, Val_t>(1.0) + L_m1 * c3), m2);
}

// did I do this right by applying the function for every color?
template<typename T>
T HDR10_HLG(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    
    // done with log2 so constants are different
    const Val_t a = 0.1239574303172;
    const T b = promote<T, Val_t>(0.02372241);
    const T c = promote<T, Val_t>(1.0042934693729);
    typedef conditional_t<is_vector_v<T>, vector<bool, vector_traits<T>::Dimension>, bool> Bool_t;
    Bool_t right = (_linear > promote<T, Val_t>(1.0 / 12.0));
    return mix(sqrt(_linear * Val_t(3.0)), log2(_linear - b) * a + c, right);
}

template<typename T>
T AdobeRGB(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    return pow(_linear, promote<T, Val_t>(1.0 / 2.19921875));
}

template<typename T>
T Gamma_2_2(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    return pow(_linear, promote<T, Val_t>(1.0 / 2.2));
}

template<typename T>
T ACEScc(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    typedef conditional_t<is_vector_v<T>, vector<bool, vector_traits<T>::Dimension>, bool> Bool_t;
    Bool_t mid = (_linear >= promote<T, Val_t>(0.0));
    Bool_t right = (_linear >= promote<T, Val_t>(0.000030517578125));
    return (log2(mix(promote<T, Val_t>(0.0000152587890625), promote<T, Val_t>(0.0), right) + _linear * mix(promote<T, Val_t>(0.0), mix(promote<T, Val_t>(0.5), promote<T, Val_t>(1.0), right), mid)) + promote<T, Val_t>(9.72)) / Val_t(17.52);
}

template<typename T>
T ACEScct(NBL_CONST_REF_ARG(T) _linear)
{
    typedef typename scalar_type<T>::type Val_t;
    typedef conditional_t<is_vector_v<T>, vector<bool, vector_traits<T>::Dimension>, bool> Bool_t;
    Bool_t right = (_linear > promote<T, Val_t>(0.0078125));
    return mix(Val_t(10.5402377416545) * _linear + promote<T, Val_t>(0.0729055341958355), (log2(_linear) + promote<T, Val_t>(9.72)) / Val_t(17.52), right);
}

}
}
}
}

#endif