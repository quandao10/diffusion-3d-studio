# Final presentation script (about 7¾ minutes)

Times assume a calm pace of about 150 words a minute. Text in [brackets] is an action, not something to say.

**Before the talk:** open the live site and start one Challenge round (it takes about 2.5 minutes), so a finished model is ready for the demo.

---

## 1. Diffusion 3D Studio (0:00–0:20)

Hi everyone, I'm [your name]. My project is Diffusion 3D Studio. You type a description of an object, the computer builds it in 3D in about two and a half minutes, and then an AI judge tries to guess what you made. All the models along the bottom were made from text, shown from the front and the back.

## 2. How the Game Works (0:20–1:35, with demo)

So how does the game work? You get a secret object, say a lighthouse, and you have to describe it without naming it. You can’t use the words “lighthouse” or “beacon”. So you might write “a tall red and white striped coastal tower with a lamp room on top”. The server turns that into a 3D model, and you can watch it take shape. When it’s done there’s a photo shoot: you rotate the model, move the light and take up to three photos. The judge only sees your photos and picks which of 40 objects it is. If it’s right you get points, and harder objects are worth more.

Let me show you quickly.

[Demo, about 30 seconds: open the round you started before the talk, take a photo, send it to the judge. If the internet fails, point at the screenshot: the judge said lighthouse with 79%.]

## 3. Challenge 1: Consistent 3D from Text (1:35–1:45)

The first big challenge was getting good 3D out of text. To explain why that’s hard, I first need to show how the generation works.

## 4. How SDS Works (1:45–2:35)

The method is called SDS, score distillation sampling. There’s no 3D training data. I start with a blob of 3D Gaussians and use a normal 2D text-to-image model as a teacher.

Every step, I render the model from a random camera and add some noise to the image. The diffusion model tries to guess that noise, given my prompt. If the image already matched the prompt, its guess would be close to the real noise. The difference tells me how to change the image, and I push that back through the renderer into the 3D model.

After about 500 steps, the grey blob turns into the mushroom house at the bottom. The catch is that the teacher only ever sees one 2D image at a time.

## 5. Janus Problem: SDS vs. MVDream (2:35–3:45)

And here’s what goes wrong because of that. On the left is plain SDS with Stable Diffusion. From the front, it’s a corgi. From the back… it’s also the front of a corgi. This is called the Janus problem, after the Roman god with two faces. The 2D model has mostly seen dogs from the front, so it pulls every angle toward a front view.

On the right, I switched the teacher to MVDream. It’s trained to generate four views of the same object at once, with known camera angles, so it knows what the back of a dog should look like.

One thing that surprised me: the CLIP score barely moved, 26.4 versus 25.9. CLIP looks at one image at a time, so it can’t see that the dog has two faces. That’s why I always check the front and the back.

## 6. Challenge 2: Fast Enough for a Game (3:45–4:00)

The second challenge was speed. My original plan was a NeRF, like in the DreamFusion paper. But a game round can’t take hours, so I switched to 3D Gaussians. Let me show you why that’s so much faster.

## 7. How NeRF and Gaussians Draw (4:00–5:15)

Here’s the difference in how they draw a picture.

A NeRF stores the object inside a neural network. To draw one pixel, you shoot a ray from the camera, put dots along it, and ask the network at every dot: what colour is here, and is anything here? Most of those dots, the white ones, are empty space, but you still pay for them. Do that for every pixel and it’s a huge number of network calls for a single image, and SDS needs thousands of images.

Gaussians store the object as a plain list of coloured blobs. This is the real mushroom house, a few thousand of its 300,000 blobs. To draw an image, the GPU just projects each blob onto the screen and blends them, like drawing stickers. There’s no network, and nothing is spent on empty space.

## 8. From Hours to Minutes (5:15–6:05)

And here are the numbers. The DreamFusion paper, which uses a NeRF, takes about an hour and a half per model, on Google TPUs. My Gaussian version of the mushroom house trained in 47 seconds on one A100.

It’s not a perfectly fair race, because the hardware and the number of steps are different. But it’s the difference between waiting an hour and playing a round.

And because the model is just blobs, I can also draw it in the browser at 60 frames per second, so players can turn it around freely during the photo shoot.

## 9. Choosing the Number of Steps (6:05–7:00)

Gaussians made each step fast. The next question was how many steps. So I tried different numbers. Each row is the same five prompts. At 300 steps it’s still blurry, and 500 looks the best. After that it gets worse: the colours burn out, like the bright red mushroom and the neon pineapple in the bottom row.

So I fixed it at 500 steps. With MVDream that’s about 150 seconds per model, start to finish. The lab GPUs are shared, so the server starts a job on any GPU with enough free memory. When I ran six rounds at the same time, each one still finished in about 166 seconds.

## 10. Playtest Results (7:00–7:30, optional)

Finally, five people played the game. They won five of nine rounds, rated the fun 6 to 7 out of 10, and the controls 5 to 7. The surprising number is the last one: the photos only beat the automatic preview in half the rounds, so you can lose points by taking a bad photo. The next fix is to keep whichever score is better.

## 11. Questions? (7:30–7:45)

To sum up: MVDream fixed the two-faced models, and switching from NeRF to Gaussians with a 500-step budget brought each model down to about two and a half minutes, which is what makes it a game. Thank you, I’m happy to take questions.

---

## Backup answers for Q&A

- **Why Gaussians and not a mesh?** They’re fast to optimize and to render in the browser, and there’s no meshing step.
- **Why CLIP as the judge?** It works on any list of labels without training, and it got 48 of 50 generated models right.
- **What if all the GPUs are busy?** The job waits in a queue, and the player sees the expected wait before submitting.
- **Why not more steps for better quality?** More steps made it worse: from 800 steps the colours over-saturate (slide 9).
- **Is the NeRF comparison fair?** Not exactly. The 1.5 hours is from the DreamFusion paper (15,000 steps on a 4-chip TPUv4), and I didn’t run a NeRF myself. But 47 seconds against an hour and a half is about a 100× gap.
- **Why is NeRF slow, in one line?** It asks a neural network about many points along every pixel’s ray, most of them empty. Gaussians are drawn directly, like stickers.
- **Did you lose anything by not using NeRF?** Gaussians can look a bit fuzzy up close, and there’s no clean surface. That’s fine for a game, and they render at 60 FPS in the browser.
