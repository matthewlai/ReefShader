# Theory - How does all this work?

## Problem 1: Colour Correction

![Water absorption coefficient by wavelength](doc/images/water_absorption.jpg)

The most obvious problem with dive videos straight out of the camera is the heavy green/blue tint, as a result of water having [almost 10x higher attenuation coefficient for red than green and 100x compared to blue](https://en.wikipedia.org/wiki/Electromagnetic_absorption_by_water) (see above). Therefore, the deeper we go, the less red there will be in the illumination, which also means much less red being reflected by objects, to be captured by our camera.

The second problem with shooting underwater is that there is a lot of (often literal) shit floating around in the ocean. This creates a haze effect that is similar to fog on land, where distant objects look less sharp and get elevated base level diffuse brightness (aka look foggy).

While the problems are easy to understand, the correct solution is much less clear, and naive solutions tend to have really bad failure modes. We have two methods implemented.

### Solution 1: Histogram Stretching + Dark Channel Prior

The first solution is based on histogram stretching and dark channel priors. 

This combination has the advantage of being very fast, and works reasonably well for shallower single depth shots.

#### Histogram Stretching

Since the problem is the lack of red, the obvious solution is to just amplify red. This is basically how auto white-balance works on land, based on the *grey world assumption*  (typical scenes average to grey, so if they instead average to something not grey, we can adjust channel gains to make it grey), and it works pretty well.

Under water, this works reasonably well for shallow shots of the seabed, where the entire scene is at the same distance from the camera. However, in deeper scenes where there is barely any red at all, this would require an extremely high gain for red, and we get amplified sensor noise instead (red speckles). At the end of the day, we can't recover information that isn't there. Similarly, if the scene has different depths (eg an angled shot of the seabed, or a shot that is half seabed and half open ocean), we would still get the green tint and the haze in the parts far away from the camera, since our histogram analysis is global.

#### Dark Channel Prior

This class of dehazing techniques were introduced by He et al. 2010 [1], originally for dehazing land-based images. They made the observation that in a non-hazy scene, there will always be pixels with very low red, pixels with very low blue, and pixels with very low green. Therefore, if everything in a region has minimum 0.2 R/G/B, the region is likely to be foggy, and can be defogged by subtracting 0.2 from all R/G/B values, putting "blackpoint" back at black. This works really well on land, and won the authors the best paper award at CVPR 2009.

It requires some adaptation to work under water, because we will always have very low red simply because red can't go that deep. The obvious adaptation is to only use green and blue, and this was explored in Drews et al. 2013 [2] and Drews et al. 2016 [3]. This is the variant that we have implemented as one of the options in ReefShader.

TODO: There is also a red channel prior variant where the red channel is inverted. This has not been implemented.

### Solution 2: Ancuti Fusion (2018)

We have also implemented a newer and much more complex algorithm that tries to fix both the red attenuation and the haze in one go. This was introduced by Ancuti et al. 2018 [4], so we call it Ancuti Fusion.

This algorithm has multiple stages:
1. **Compensate red using green.** The idea being that if a pixel has very low red, and the scene has very low red on average (so it's not just this pixel not being red in a scene with plenty of red light), we add some of the green channel value to red. This is a bit counter-intuitive, but I believe this is basically another variant of the grey world assumption (if a pixel has high green, it's also more likely to have high red, since it's more likely to be bright in general). I am a bit skeptical of this reasoning, but empirically it seems to work pretty well.
2. **Generate two enhanced images.** One that is sharpened, and one with increased contrast (these are configurable in ReefShader). The motivation being that the sharpening helps with counteracting scattering caused by shit in the water, and the increasing contrast helps with dehazing (making shadows darker).
3. **Generate three(!) heuristic maps to try to determine which version is better for each part of the image.** The first map measures edges and fine texture (detecting regions with complex edges, which would make the sharpened version preferred). The second map measures saliency (which parts of the image stands out). The third map measures saturation.
4. **Use the three maps to merge the two enhance images.** The three maps tell the algorithm which of the high contrast vs high sharpness images to use for each pixel, and they are blended together using that, with Laplacian pyramid fusion (Burt and Adelson, 1983[5]) to blend images together in a frequency-aware way, where smooth regions are blended slowly, and edges are blended sharply to prevent ghosting. I've found [this Youtube video](https://www.youtube.com/watch?v=U7qa7i0K9C4) that explains it well.

Empirically, the results seem better than Solution 1 in most cases, but it is much slower, as you would expect from the many steps. On a M5 I get approximately 15 FPS with 4K videos with our GPU implementation.

I recommend starting with this option unless you have a very slow computer.

## Problem 2: Wobbly Stabilisation

In-camera stabilisation is one of the headline features in action cameras, and they always have those super impressive influencer videos of someone running or dirt biking with the camera in their hands, and the video coming out completely smooth.

However, if you have tried filming underwater with stabilisation turned on, you probably found the result very underwhelming. Why?

This is not a case of false advertisement - on land, the stabilisation does actually work as well as advertised. What is it about shooting under water that breaks it?

The speed of light. The speed of light is about a factor of 1.33 slower in water. Depends a bit on wavelength, temperature, and salinity, but for our purposes 1.33 is close enough.

This causes light to refract, or bend, as it enters the dive casing and transitions from water to air. This causes significant additional lens distortion (in this case, it looks like corners are stretched out).

The thing about stabilisation is that it assumes the input image is a rectilinear projection (aka looks like an undistorted image, where all straight lines in the real world remain straight in the image), since it stabilises by rotating, translating, and scaling the image to counteract motion. If the image is distorted, translating and rotating it would do weird things to it.

So the in-camera stabilisation algorithm first performs distortion removal (the wide angle lenses on these cameras have strong distortion), before stabilising. But it doesn't know that we are in water, so there is still a lot of distortion left. Trying to stabilise these distorted images result in weird effects.

### Solution: Index-of-Refraction-aware Stabilisation

We have the camera record motion data, but NOT try to do the stabilisation. In post-processing, we perform the correct lens un-distortion, AND THEN do the stabilisation.

**IMPORTANT:** Always disable in-camera stabilisation when filming under water!

[Gyroflow](https://gyroflow.xyz/) is an amazing piece of software that can do all this for us, and ReefShader uses Gyroflow core as a library to perform the lens undistortion and stabilisation.

# Processing Pipeline

1. Frames from FFmpeg decode in 8/10-bit YUV420 (accelerated decode with results in CPU RAM).
2. Undo chroma-subsampling and convert to RGBA64 (GPU).
3. Zero-copy transfer to Gyroflow for lens distortion removal and stabilisation (GPU).
4. Colour conversion to linear (LUT and/or Rec.709 EOTF).
5. Ancuti Fusion or DCP + histogram (GPU).
6. Crop and zoom (GPU).
7. Add overlay (CPU).
8. Colour conversion to Rec.709 (CPU).
9. Convert to YUV420 and encode (accelerated encode).

[1] He, K., Sun, J., & Tang, X. (2010). Single image haze removal using dark channel prior. IEEE transactions on pattern analysis and machine intelligence, 33(12), 2341-2353.
[2] Drews, Paul, et al. "Transmission estimation in underwater single images." Proceedings of the IEEE international conference on computer vision workshops. 2013.
[3] Drews, Paulo LJ, et al. "Underwater depth estimation and image restoration based on single images." IEEE computer graphics and applications 36.2 (2016): 24-35.
[4] Ancuti, Codruta O., et al. "Color balance and fusion for underwater image enhancement." IEEE Transactions on image processing 27.1 (2017): 379-393.
[5] Burt, Peter J., and Edward H. Adelson. "A multiresolution spline with application to image mosaics." ACM Transactions on Graphics (ToG) 2.4 (1983): 217-236.