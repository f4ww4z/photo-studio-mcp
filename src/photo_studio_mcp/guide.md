# Photo studio guide

For natural-looking edits of event, group and indoor photos. The aim is a picture that looks
like a better camera took it, not one that looks edited.

## Flow

1. **Keep the originals.** This server only creates new files (`name_enhanced.jpg`,
   `name_cropped.jpg`, `name_preview.jpg`, then `-2`, `-3`, ...).
2. **Analyse** with `analyze_photo`. Read the warnings before promising anything.
3. **Edit** with `edit_photo`, or `edit_photos` for a set from the same occasion. Use the same
   settings across a set so it looks consistent.
4. **Look.** View the preview (every result also names its `preview` file), then open the saved
   file and zoom in on faces, hands, text, screens, bright lamps and the edges around people.
   If you cannot see images, say so and ask the user to check.
5. **Retune** one or two settings at a time. Model results are cached, so a rerun is quick.
6. **Show the user** before anything replaces an original or gets shared.

## What happens by default

- **No AI model changes the picture.** Colour, light, noise reduction and sharpening are ordinary
  image processing. AI is used only to find areas and faces, so the edits land in the right place.
  The result keeps the size of the source, and people keep their real skin texture.
- **Nothing is cropped.**

Only when the user asks:

- `ai=true` adds AI JPEG repair, denoising, enlargement (1.4 to 2 times) and identity-checked face
  sharpening. Faces get crisper but can look smooth or slightly drawn. Good for larger pictures.
- `crop=true`, or naming an `aspect`, also saves a cropped and straightened copy.

## The professional order, and why

The server works in this order. Follow it too when you retune: fix the earliest wrong step first.

1. **Clean up.** JPEG blocks and noise go first, or every later step amplifies them.
2. **White balance.** Measured from walls and ceiling. Fluorescent light leaves a green cast;
   correct it before any creative colour. Grading is not a repair for wrong white balance.
3. **Exposure**, then highlights and shadows: lamps and white shirts are rolled off, not clipped.
4. **Dodge and burn.** Eyes go to the brightest, most contrasty, most saturated place, so make
   that place the people. The background is burned with distance from people, through a
   luminosity mask (bright walls, tables and ceilings go down, shadows stay open); people are
   dodged mostly in the midtones; faces lost in shadow are recovered. Masks are wide and soft.
   If you can see the mask, it is too strong. In photos over 2000 px the outlines of people are
   found again in close-ups, so that light for people stops at their real edge.
5. **Calm competing colours.** Loud blue chairs or carpets lose saturation and brightness.
6. **Contrast**: a gentle S-curve; local contrast on fabric, little on skin and plain walls.
7. **Colour grade** with shadow, midtone and highlight wheels. Set shadows and highlights first
   and keep midtones subtle, because skin lives there. Cool shadows with warm highlights is the
   classic pair. Skin is protected from the wheels and its hue nudged to a natural line.
8. **Resize, then sharpen for that size** with a small radius, then fine grain.
9. **Crop** last, if asked for. The framing itself is chosen on the original, before any of this.

With `ai=true`, faces are sharpened (with the identity check described below) after step 1, so they get the same
light and colour as everything else. Straightening resamples the finished picture slightly.

## Looks

Use one look for a whole occasion. `compare_looks` shows all of them on one sheet.

| look | character | good for |
|---|---|---|
| editorial (default) | calm darker background, cool shadows, warm highlights | events, talks, classes |
| natural | true colour, gentle light shaping | documentation, when in doubt |
| clean | bright and airy | announcements, reports |
| warm | golden, soft blacks | meals, family, community |
| cinematic | teal shadows, amber highlights, deep background | posters, hero pictures |

A look only changes defaults; anything in `settings` wins. `grade` scales its colour (0 = none).

## Settings

Pass as `settings={"name": value}`. Defaults below are for `natural` with `ai=true`; other
looks change some. Without AI these start lower, because sharpening brings out JPEG blocks and
halos: sharpen 0.15, clarity 0.12, grain 0.3, and output_scale is 1.

| setting | default | range | use it when |
|---|---|---|---|
| wall_target | 0.77 | 0.4 to 0.95 | walls look too dull (up) or washed out (down) |
| max_gain | 1.9 | 1 to 4 | limits how far a dark picture is brightened |
| person_lift | 0.09 | -0.3 to 0.6 | people are too dark or too bright |
| skin_lift | 0.05 | -0.3 to 0.5 | faces specifically |
| ceiling | -0.06 | -0.5 to 0.3 | ceiling draws the eye |
| floor | -0.08 | -0.5 to 0.3 | floor draws the eye |
| wb | 0.9 | 0 to 1 | lower it to keep a warm evening mood |
| chair_sat | 0.80 | 0 to 1.5 | blue chairs or tables shout |
| floor_sat | 0.82 | 0 to 1.5 | blue carpet shouts |
| vibrance | 0.14 | -0.5 to 0.6 | colours look flat or too rich |
| clarity | 0.28 | 0 to 1 | fabric and objects look flat or gritty |
| sharpen | 0.55 | 0 to 2 | lower it if you see halos or grain |
| contrast | 0.38 | -0.5 to 1 | flat or harsh tones |
| vignette | 0.10 | 0 to 0.6 | corner darkening |
| burn | 0.45 | 0 to 1.5 | background competes (up) or room looks gloomy (down) |
| dodge | 0.30 | 0 to 1 | people do not stand out (up) or look lit from nowhere (down) |
| face_rescue | 0.7 | 0 to 1 | faces in shadow; does not even out complexions |
| skin_even | 0.35 | 0 to 1 | blotchy, green or orange skin |
| grade | 1.0 | 0 to 2 | strength of the look's colour |
| grain | 0.5 | 0 to 3 | hides plastic smoothness |
| output_scale | 0 | 0 to 2 | size relative to the source (0.25 or more); 0 picks it from face size. Sources of 2400 px or more are never enlarged |
| warmth | 0 | -0.05 to 0.05 | warmer or cooler highlights |

## Faces

Without AI, faces only get light, colour and gentle sharpening; soft faces stay soft. The rest of
this section is about `ai=true`. Each face at least 16 px high is super-resolved by networks trained for fidelity (not
generatively restored) and blended in. A face recogniser compares the result with the original;
the strongest blend that still reads as the same person is used, and if none does the face is left
as it was. The report lists height, blend weight and similarity for each face. Faces over 400 px
high are left alone.

**Why faces look blurred, and what helps.** Sharpness is relative. Faces look soft when furniture
around them is crisper, and when a small picture is enlarged. So objects get no more added detail
than people, and photos with small faces are enlarged only about 1.4 times. Raising
`output_scale` gives more pixels but softer faces. Motion blur is not repaired: deblurring networks
were tried on small faces and changed who people looked like.

**Do not invent faces.** Never follow up with GFPGAN, CodeFormer, a generative "enhance" or an
image model that redraws people: they produce a plausible stranger. A slightly soft real face
is better than a sharp wrong one. The recogniser score is a safety net, not proof: look.

## Text and screens

Leave on-screen text, slides, posters and signs as they are. Never retype, redraw or
"clean up" lettering. After editing, check that it reads exactly as in the original.

## Crop rules

For `crop_photo`, and `edit_photo` with `crop=true` or an `aspect`.

- Every detected face stays inside, with about half a face height of room.
- A lit screen is never cut further than the camera already cut it.
- At least 45% of the picture is kept.
- Preferences: eyes near the upper third, the main person near a third line (groups centred),
  modest headroom, less bare ceiling and floor, no edges slicing through people.
- A small roll (0.4 to 4 degrees) is straightened when the straight lines agree on it.
- If nothing is clearly better, the full frame is kept.

The rules only know about faces and broad areas. Check that the crop did not remove something
that matters to the user: an object being handed over, a banner, a hand gesture. If it did, use
the full-frame picture, which is always saved, or another aspect.

## Limits

- Detail that the camera or a messaging app threw away cannot come back. Faces under about
  40 px look crisp at normal viewing size but not when zoomed in; ask for the original file.
- Motion blur and missed focus are not repaired.
- Faces that the detector misses (turned away, heavily covered) are not protected by the crop
  rules.
- Blown highlights stay blown. Rim light on hair, ears or a neck is lifted along with the person
  and can end up too bright: lower `person_lift` and `dodge`.
- Outlines are good, not perfect. Zoom in where skin meets a wall of the same colour.
- Output is JPEG; camera metadata is not copied.

## Common mistakes

- Creative colour before white balance and exposure are right.
- Too much clarity, saturation or sharpening; crunchy edges and halos.
- Lifting every shadow until the picture is flat. Depth needs some dark.
- Orange, grey or plastic skin. Check skin again after grading.
- A different look for each photo of one event.

## Where this comes from

The method is a synthesis, in our own words, of common practice in these tutorials. They give
few numbers, so the values here were tuned by eye on indoor event photos.

- Workflow order: <https://aftershoot.com/blog/how-to-edit-photos-like-a-pro-guide/>
- Dodging and burning with luminosity masks:
  <https://goodlight.us/writing/luminositypainting/luminositypainting-1.html>,
  <https://fotographee.com/dodge-burn-smart-way-luminosity-masks/>
- Colour grading: <https://digital-photography-school.com/lightroom-color-grading>,
  <https://www.adorama.com/alc/guide-to-color-grading/>
- Skin and fluorescent light: <https://dailyphototips.com/editing/skin-tones/>
