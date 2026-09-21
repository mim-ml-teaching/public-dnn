---
layout: default
title: Deep Neural Networks 2026/27
---

Links:
* [Moodle](https://moodle.mimuw.edu.pl/course/view.php?id=2971)
* [USOS](https://usosweb.mimuw.edu.pl/kontroler.php?_action=katalog2/przedmioty/pokazPrzedmiot&kod=1000-317bDNN)


# Lectures

Interactive slides (open in a browser; press `f` for fullscreen) and PDF versions for printing.

1. (Oct 7): [Neural networks: flexible functions, gradient descent, generalization](slides/lectures/01-intro/) ([PDF](slides/pdf/01-intro.pdf))
2. (Oct 14): [PyTorch from scratch — automatic differentiation](slides/pdf/02-Pytorch_from_Scratch.pptx), [[utorch](https://github.com/adendek/utorch)] (Adam Dendek)
3. (Oct 21): [optimizers, regularization](slides/pdf/DL2627_Lecture_3.pdf)
4. (Oct 28): [log-loss, saturation, BatchNorm, skip connections](slides/pdf/DL2627_Lecture_4.pdf)
5. (Nov 4): [Flow matching](slides/lectures/05-flow-matching/) ([PDF](slides/pdf/05-flow-matching.pdf)) (Mateusz Wyszyński)
6. (Nov 13): [Convolutional neural networks: from LeNet to ResNet](slides/lectures/06-convnets/) ([PDF](slides/pdf/06-convnets.pdf))
7. (Nov 18): [Segmentation and detection: convnets that output images and boxes](slides/lectures/07-segmentation-detection/) ([PDF](slides/pdf/07-segmentation-detection.pdf))
8. (Nov 25): [Sequences and recurrence: language models, from counting to recurrent networks](slides/lectures/08-sequences/) ([PDF](slides/pdf/08-sequences.pdf))
9. (Dec 2): [Attention and the transformer: look back at every earlier state](slides/lectures/09-attention/) ([PDF](slides/pdf/09-attention.pdf))
10. (Dec 9): [KV-cache](slides/lectures/10-kv-cache/) ([PDF](slides/pdf/10-kv-cache.pdf))
11. (Dec 9): [Reinforcement learning and deep Q-networks](slides/lectures/11-dqn/) ([PDF](slides/pdf/11-dqn.pdf))
12. (Dec 16): [Policy gradient methods](slides/lectures/12-policy-gradients/) ([PDF](slides/pdf/12-policy-gradients.pdf))
13. (Jan 13): Transformers continued (Large Language Models)
14. (Jan 20): Model-based RL, AlphaGo, ChatGPT


* [Recordings](https://drive.google.com/drive/folders/10w99lp-8kn8r7G58kPuz2t_Ip6KXAMrc)


# Labs

* Lab1: [EDA, linear regression, cross-validation](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab01/dnn01-EDA.ipynb)
* Lab2: [MSLE, chain rule](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab02/dnn02-MSLE.ipynb) ([slides](https://mim-ml-teaching.github.io/public-dnn/presentations/backprop-pres/backprop-pres.pdf) on the chain rule)
* Lab3: [Backpropagation](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab03/dnn03-backprop.ipynb) (see [leaflet](https://mim-ml-teaching.github.io/public-dnn/presentations/backprop-pres/backprop-leaflet.pdf), slides above, and [3blue1brown's video](https://www.youtube.com/watch?v=Ilg3gGewQ5U))
* Lab4: [Better MNIST](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab04/dnn04-better-MNIST.ipynb) (see also [slides](https://mim-ml-teaching.github.io/public-dnn/presentations/loss-pres/softmax-and-cross-entropy.pdf))
* Lab5: [PyTorch basics](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab05/dnn05-torch.ipynb)
* Lab6: [Deeper networks](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab06/dnn06-deeper-nets.ipynb)
* Lab7:
  [Convolutions](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab07/dnn07-conv.ipynb);
  [ResNet](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab07/dnn07a-ResNet.ipynb);
  [UNet](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab07/dnn07b-UNet.ipynb)
* Lab8:
  [Adversarial attacks](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab08/dnn08a-adversarial-attack.ipynb) (see also: [turtle](https://www.youtube.com/watch?v=YXy6oX1iNoA));
  [Occlusion](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab08/dnn08b-occlusion.ipynb);
  [Dataset exploration](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab08/dnn08c-dataset-exploration.ipynb)
* Lab9: [GANs](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab09/dnn09-GAN.ipynb)
* Lab10 (December 8-11, note that Friday groups do Transformers before GANs):
  * [Transformers](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab10/dnn10-transformer.ipynb)
  * [RNN and LSTM](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab10/dnn10b-RNN.ipynb)
* Lab11 (Dec 15-17, Jan 8): [VAE](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/lab11/dnn11-VAE.ipynb) (see also [slides](https://mim-ml-teaching.github.io/public-dnn/presentations/vae-pres/vae.pdf))
* Lab12 (Jan 7, 12, 13, and 15): DQN.
* Lab13 (Jan 14, 19, 20, and 22): Policy gradient.
* Lab14 (only Thursday groups, Jan 21): old exams.

* Coding exercises:
  1. [Periodic boundary conditions](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/ex01-periodic-boundary.ipynb)
  2. [Patch pooling (2024/25 exam's coding task 1)](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2024-25/t1-patch-pooling.ipynb) (with an added discussion of multi-array indexing).


<br>


# Homeworks
Announcements on Slack `#dnn-general`, questions on `#dnn-hw1`, `#dnn-hw2`, `#dnn-hw3`.

* HW1 (12pt): [DeepGate FaceRec](https://moodle.mimuw.edu.pl/mod/assign/view.php?id=192297)
  * Deadline: ~~Wednesday 9 XII~~ Thursday 10 XII, 23:59
  * Submissions: pushed to your private fork, visible as `https://github.com/mim-dnn-homeworks/dnn-deepgate-facerec-USERNAME/pull/1/changes` with your GitHub account instead of USERNAME (see original instructions on Slack, #dnn-general Nov 20).
* HW2 (15pt): [DeepSeek-V3 Transformer](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/hw/2026-27/hw2_student.ipynb)
  * Deadline: Tuesday, 12 I, 23:59.
  * Submissions: zip submitted [on Moodle](https://moodle.mimuw.edu.pl/mod/assign/view.php?id=184424).
* HW3 (9pt): reinforcement learning
  * Deadline: Friday 29 I, 23:59 (during the exam session).
  * Submissions: TBA.

Each homework will be announced around 2 weeks before the deadline.

<br>
<br>


# Old exams

* [Quizzes (theory parts)](https://github.com/mim-ml-teaching/public-dnn/tree/main/exams/quizzes-202021-202324.pdf) 2020/21 – 2023/24
* 2025-26:
      [t1: stripe midpoints](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2025-26/t1-stripe-midpoints.ipynb),
      [t2: p-tuning](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2025-26/t2-p-tuning.ipynb),
      [retake t1: fine-tuning with cached embeddings](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2025-26/retake-t1-cache.ipynb),
      [retake t2: bellman updates](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2025-26/retake-t2-bellman-updates.ipynb)
* 2024-25.
       [t1: patch pooling](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2024-25/t1-patch-pooling.ipynb),
       [t2: linear probe](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2024-25/t2-linear-probe.ipynb),
       [retake: latent space classifier](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2024-25/retake-latent-space-classifier.ipynb)
* 2023-24.
       [t1: custom attention](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2023-24/t1-custom-attention.ipynb),
       [t2: predict position from padding](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2023-24/t2-predict-position-from-padding.ipynb),
       [retake: rotated MNIST](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2023-24/retake-rotatedMNIST.ipynb)
* 2022-23.
       [t1: RGBNet](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2022-23/t1-RGBNet.ipynb),
       [t2: around max](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2022-23/t2-around-max.ipynb),
       [retake t1: ensembling](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2022-23/retake-t1-ensembling.ipynb),
       [retake t2: likelihood](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2022-23/retake-t2-likelihood.ipynb)
* 2021-22.
       [t1: important pixels](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2021-22/t1-important-pixels.ipynb),
       [t2: peephole LSTM](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2021-22/t2-peephole-LSTM.ipynb)
* 2020-21.
       [t1: goldfish-to-shark](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2020-21/t1-goldfish-to-shark.ipynb),
       [t2: occlusion](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2020-21/t2-occlusion.ipynb),
       [retake: 1D convolution](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/exams/2020-21/retake-1D-convolution.ipynb)


<br>
<br>

---

<br>

# Rules
* 46 points for labs, you need **≥ 30** points to pass:
  * 10 points for the entry quiz (Nov 3-6).
  * 36 (12 + 15 + 9) points for homeworks.
* 54 points for the exam, you need ≥ 26 points to pass.
* up to 10 points for extra effort. These points are awarded by lab instructors for extra effort (e.g. solving optional tasks, presenting solved scenarios from previous classes, finding a significantly better solution), up to 3 points at a time.

Total: 110 points possible.
To pass, you need to pass both the homework threshold and the exam.
Grading scale:
* ≥ 90 points: 5.0
* ≥ 80 points: 4.5
* ≥ 70 points: 4.0
* ≥ 60 points: 3.5
* ≥ 50 points: 3.0

Lower thresholds for grades and for passing may be announced after grading is done.

## Entry quiz
The entry quiz (a random subset of 10 questions from the [public list](https://docs.google.com/document/d/1gQeiAG-1hZpSuZ0PaLAELCKuHNdGjYn3C2Qf1nHs2g8/edit?usp=sharing)) will be held at the beginning of the labs on November 3-6.
No notes or other materials allowed.
Please be in the labs on time.
If you're sick or very late, you can take the quiz on the next labs.
No retake allowed.

## Homework rules
There will be three homework assignments, in the form of larger lab-like scenarios to be solved individually at home.
There may be an uneven distribution of points for the three assignments.
You may be asked to explain your solution to homework graders.

### Late submissions
Each homework may be submitted within its announced deadline or late (until the start of the exam session, so by January 22nd, unless a given homework assignment's graders allow later submissions).
Late submissions have their score multiplied by 0.6.
You may submit both on-time and late, but only the last submission's grade will be used (even if it is worse after the 0.6 multiplier).

* If you are late by less than 10 minutes, your homework score will be unchanged.
* If you are late by less than 8 hours, your score will be multiplied by 0.9.
* Otherwise, your score will be multiplied by 0.6.

### Use of LLMs and AI code assistants
* Using generative AI / LLMs to generate code (including auto-complete or copying from chat) is not allowed.
* Using chats for explanations is allowed on this course.
* Each homework may have individual exceptions (e.g. for plotting).

Regardless of those rules, we discourage relying on AI too much - some effort is necessary for learning, and AI use tends to give fleeting, superficial, illusory understanding.
Ask lab instructors and homework authors - that's what we're here for, and we need your questions to gauge what's difficult or unclear (and what's too easy or boring).

### Exam pass
There will be a free exam pass (with the highest grade) given to some number of students with the top total scores for homeworks (*excluding* points for lab activity and the entry quiz).
This requires submitting the last homework earlier: details will be announced with HW3.
Last year the threshold was 49.0 / 50.0 points and only a few students got the pass.



## Exam rules
All the numbers may change slightly. Note that the exam reservation may be longer, just in case of delays.

The exam will have two parts (both take place in the labs):
* Theoretical (18 pt, 30 min): quiz with nine multiple-choice and open questions (unrelated to the entry quiz). No materials allowed (empty paper for calculations is OK; no calculators).
* A short break (10-15 min).
* Practical (18+18 pt, 3 hours): two notebooks. Any communication, AI code assistants, or looking for solutions on the internet is NOT allowed.

<details markdown="1"><summary>Materials allowed (click to expand)</summary>
<ul>
<li>code and notes written earlier by yourself (you will need to upload it to Moodle before the exam; text, markdown, html, python code/notebooks are OK; formats like .docx or .odt are NOT supported)</li>
<li>internet for documentation and definitions only (all relevant packages like PyTorch).</li>
</ul>
</details>

<br>

<details markdown="1"><summary>Exam organization (click to expand)</summary>
<ul>
  <li>For non-urgent questions, use the Moodle forum.</li>
  <li>Please check that forum regularly, as clarifications will only be announced there (errors in tasks will be announced verbally in each room).</li>
  <li>You will work on lab computers with a restricted Linux (Ubuntu) environment and mostly no internet.</li>
  <li>During the practical part you will have access to VS Code (with Python, Jupyter, Pylance, Ruff extensions).</li>
  <li>You can also use Jupyter Lab for if you prefer (locally, not Colab, but essentially the same setup).</li>
  <li>Instead of the regular documentation for PyTorch and a few other packages, only <a href="https://devdocs.io">devdocs.io</a> will be available. Please familiarize yourself with it before the exam.</li>
  <li>You will get a paper ticket at the entrance to the labs, with a room number and a login/pass for the PC.</li>
  <li>You will need your central account credentials to log in to Moodle during the exam.</li>
</ul>
</details>

<br>

### Retake rules
The retake exam will be similar, except that:
* There might be one practical task instead of two.
* All the thresholds will be different (in particular the threshold required for getting a passing grade).
* It might not be possible to get a grade higher than 4 on the retake.
* You can only retake the exam as a whole (not just the theory or just the practical part).
* If you come for the retake exam, only the retake counts (not the best of both exams), even if you don't submit anything.


<br><br>

---

<br>

# ML Bootcamp

<details markdown="1"><summary>(click to expand)</summary>

The "ML Bootcamp" consists optional extra sessions in the evenings, open to everyone:<br>
Mondays & Wednesdays, 18:15, for the first four weeks of the semester (you can choose any subset), rooms [3043](https://www.mimuw.edu.pl/pl/dojazd-i-plan/?room=3043)/[3044](https://www.mimuw.edu.pl/pl/dojazd-i-plan/?room=3044).<br>
(In USOS these dates had to be assigned somewhere, so they figure as part of groups 10 & 11, but they are not related in any way to the actual Tuesday 12:15 and 14:15 lab groups).

It is aimed to help you refresh or catch-up on foundations like NumPy, Pandas, gradients or linear regression, which are prerequisites for the DNN course.<br>
You can also just come and ask any questions, in particular about previous labs (of course we also encourage you to ask questions during labs and on Slack).


**Instructors:** Michał Krutul, Maciej Stefaniak

* Notebook 1: [NumPy & Pandas basics](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/bootcamp-ml/Lab_1%262_Numpy_Pandas_student_version.ipynb)

* Notebook 2: [Linear Regression](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/bootcamp-ml/Lab_3_linear_regression_student_version.ipynb)

* Notebook 3: [Logistic Regression](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/bootcamp-ml/Lab_4_logistic_regression_student_version.ipynb)

* Notebook 4: [Softmax Regression](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/bootcamp-ml/Lab_4_softmax_regression_student_version.ipynb)

<!--* Lab5: [Experiment Tracking](https://colab.research.google.com/github/mim-ml-teaching/public-dnn/blob/main/bootcamp-ml/Lab_5_experiment_tracking_student_version.ipynb)-->

</details>
