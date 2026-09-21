# Image credits

| file | author | license | source |
|---|---|---|---|
| `lecture01/mark1-perceptron.jpg` | US Navy (National Museum of the U.S. Navy), photo 330-PSA-80-60 (USN 710739), released 24 June 1960 | Public domain | https://commons.wikimedia.org/wiki/File:330-PSA-80-60_(USN_710739)_(20897323365).jpg |
| `lecture06/chelsea.jpg` | Stefan van der Walt (“Chelsea the cat”, scikit-image sample data) | CC0 | `skimage.data.chelsea()` |
| `lecture06/bison.jpg` | WikiImages (Pixabay) | Pixabay Content License | taken from the 2024/25 slides (“Image by WikiImages from Pixabay”), resized to 800 px |
| `lecture05/lab-75.jpg`, `lab-83.jpg`, `lab-84.jpg` | MIMUW robot learning lab (Mateusz Wyszyński), own photos from the 2025/26 lecture deck | course authors | — |
| `lecture05/gen-robots.jpg` | generated for this deck with Z-Image-Turbo (Tongyi-MAI, Apache 2.0; 4-bit weights `mflux-community/z-image-turbo-mflux-q4` run with mflux), prompt "two black robot arms on a wooden table folding a cardboard box, bright university robotics lab, photorealistic", seed 42 | course authors | — |
| `lecture05/pi0-fig3.png` | Figure 3 of Black et al., “π0: A Vision-Language-Action Flow Model for General Robot Control”, Physical Intelligence, 2024 (cropped from the arXiv PDF; the coloured frames are added in the slide) | the authors | https://arxiv.org/abs/2410.24164 |
| `lecture05/same-picture.jpg` | still from *The Office* (US), season 7, “Search Committee” (NBC, 2011), as the “They're the same picture” meme template | © NBCUniversal, no licence; shown as a small pop-up on one slide of lecture 5 and left out of the PDF | https://imgflip.com/memetemplate/180190441/Theyre-The-Same-Picture, resized to 800 px |
| `lecture05/pi0-robot.mp4`, `pi0-robot-poster.jpg` | the π0 action-chunk denoising animation from the 2025/26 lecture deck (Mateusz Wyszyński), converted from GIF to H.264 | course authors | — |
| `lecture07/pears.jpg`, `apple.jpg` | Tracy Lundgren; Michal Jarmoluk (Pixabay) | Pixabay Content License | taken from the 2025/26 slides (“Image by … from Pixabay”), resized to 960 / 640 px |
| `lecture07/street.jpg` | Unsplash photo on Wikimedia Commons (“Pedestrians on a crosswalk”, CC0), resized to 960 px | CC0 | https://commons.wikimedia.org/wiki/File:Pedestrians_on_a_crosswalk_(Unsplash).jpg |
| `lecture07/crowd.jpg` | Unsplash photo on Wikimedia Commons (“Crosswalk in Sapporo”, CC0), cropped | CC0 | https://commons.wikimedia.org/wiki/File:Crosswalk_in_Sapporo_(Unsplash).jpg |
| `lecture07/distill/*.png` | Odena, Dumoulin & Olah, “Deconvolution and Checkerboard Artifacts”, Distill 2016 (their own figures, not the reused GAN samples) | CC BY 2.0 | https://distill.pub/2016/deconv-checkerboard/ |
| `lecture11/img/icon-{agent,action,environment,observation}.png` | Icons by Smashicons from Flaticon (from the previous year's deck), resized to 256 px | Flaticon free licence, attribution required (credited on the slide) | https://www.flaticon.com/authors/smashicons |
| `lecture11/img/road.jpg` | Photo by S. Hermann & F. Richter (pixel2013) on Pixabay (from the previous year's deck), resized to 960 px | Pixabay licence | https://pixabay.com/users/pixel2013-2364555/ |
| `lecture11/img/go.png` | “Go game Kobayashi-Kato”, Wikimedia Commons (from the previous year's deck, credited there as CC0) | CC0 / public domain | https://commons.wikimedia.org/wiki/File:Go_game_Kobayashi-Kato.png |
| `lecture12/pong.png` | Pong frame from DeepMind, “Action Values on Pong”, reproduced from slide 12 of the previous policy gradient lecture | original rights holders | https://drive.google.com/file/d/0BxXI_RttTZAhVUhpbDhiSUFFNjg/view |
| `lecture12/road-{1,2,3}.jpg` | Stills from the driving sequence on slide 21 of the previous lecture | original rights holders | https://www.youtube.com/watch?v=5qyxvdksDKQ |
| `lecture12/cameras.jpg`, `nvidia.jpg` | Camera diagram and demonstration still from slides 22–23 of the previous lecture | original rights holders | https://developer.nvidia.com/blog/deep-learning-self-driving-cars/ and https://www.youtube.com/watch?v=qhUvQiKec2U |
| `lecture12/cartpole{,-v2}.{gif,png}` | CartPole-v1 evaluation recordings and print stills from the course REINFORCE example | course authors | `reinforce/cartpole-agent/episode.gif` and `episode_v2.gif`, with stills from `eval-episode-0.mp4` and `eval_v2-episode-0.mp4` |
| `lecture12/cartpole-ppo.gif` | CartPole-v1 replay from the lecture's PPO run, seed 543 | course authors | `reinforce/ppo.py` and `reinforce/cartpole-agent/ppo.pt` |
| `lecture12/cartpole-curves{,-light}.png` | Smoothed return against environment steps for the three CartPole-v1 runs, seed 543 | course authors | `reinforce/compare_cartpole.py` and the training logs in `reinforce/cartpole-agent/comparison/` |
| `lecture12/trajectories.jpg` | Return landscape with three trajectories from slide 41 of the previous policy gradient lecture | Deep RL Bootcamp | https://sites.google.com/view/deep-rl-bootcamp/lectures |

Resized to at most 800 px. All other figures are drawn in code (`shared/widgets/`), inline SVG, or charts of our own experiments. The flow-matching models in lecture 5 are trained by `experiments/flow2d_train.mjs` (weights in `lecture05/data/`). The Nakkiran et al. figure is redrawn from digitized values (see `lecture01/data/nakkiran2019_fig1_digitized.json`).

Lecture 6: `shuffled_*.png` (MNIST: LeCun, Cortes & Burges; CIFAR-10: Krizhevsky 2009), `alexnet_conv1.png` and `fmap_*.png` are produced by our scripts in `experiments/` from the datasets and torchvision's pretrained weights.

Lecture 6, ImageNet slide: `lecture06/imagenet/*.jpg` are images from ImageNetV2 (Recht et al., 2019; Flickr photos collected with the ImageNet procedure), centre-cropped to 192 px by `experiments/imagenet_samples.py`; credited on the slide like the MNIST / CIFAR-10 samples.

Lecture 7: everything in `lecture07/data/` (segmentation maps, detections, proposals, masks, SAM masks, OWLv2 boxes) is produced by our scripts in `experiments/` (`segmentation.py`, `detection.py`, `street_boxes.py`, `two_stage.py`, `mask_head.py`, `pear_softmax.py`, `sam_points.py`, `sam_modes.py`, `open_vocab.py`) from the photos above, with torchvision's pretrained COCO / VOC models, Meta's SAM ViT-B checkpoint (Apache 2.0) and Google's OWLv2 (Apache 2.0).

Lecture 8: everything in `lecture08/data/` is produced by our scripts in `experiments/` (`char_lm.py`, `long_memory.py`, `tokenize_examples.py`, `bpe_sherlock.py`, `embeddings.py`, `tokenizer_history.py`, `lecture08_charts.py`). Training text: Arthur Conan Doyle, *The Adventures of Sherlock Holmes* (1892), Project Gutenberg eBook #1661, public domain (downloaded at run time, not stored in the repo; samples and short passages appear on the slides). `lstm.bin` / `rnn.bin` are the weights of our trained models. Tokenizers: GPT-2 (`openai-community/gpt2`, MIT; its input embedding matrix too) and gpt-oss (`openai/gpt-oss-20b`, Apache 2.0), from Hugging Face; the encodings gpt2, p50k_base, cl100k_base, o200k_base from `tiktoken` (MIT). University of Warsaw sentence: Wikipedia, CC BY-SA 4.0.

Lecture 9: everything in `lecture09/` is produced by our scripts in `experiments/` (`char_transformer.py`, `induction_heads.py`, `seq2seq_reverse.py`, `posenc_image.py`, `lecture09_charts.py`). `transformer.bin` holds the weights of our trained character transformer (same book as lecture 8). `posenc/*.png` are reconstructions of Chelsea the cat (scikit-image sample data, CC0; `lecture06/chelsea.jpg`), centre-cropped to 128 × 128.
