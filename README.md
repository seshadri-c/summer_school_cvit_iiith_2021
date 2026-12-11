# Self-Supervised Learning Tutorials: CVIT Summer School on Computer Vision 2021

Hands-on tutorial notebooks and slides for the **Self-Supervised Learning** session (19 August 2021) of the
**CVIT Summer School on Computer Vision, IIIT Hyderabad (2021)**.

The session introduces self-supervised learning through three image-level proxy tasks, where the data itself
provides the supervision: perturb an image, then train a network to recover the original.

| Task | Perturbation (network input) | Target |
|------|------------------------------|--------|
| Image colorization | grayscale version of the image | the colour image |
| Image super-resolution | image downsampled to 64x64 and resized back to 512x512 | the original 512x512 image |
| Image inpainting | image with a random 128x128 black square | the original image |

All three notebooks share the same skeleton: a PyTorch `Dataset` that builds the (input, target) pair on the fly,
a small convolutional encoder-decoder with residual blocks, train / validation / test loops with checkpointing, and an
inference cell that visualises a prediction. They are meant as a basic introduction, not as state-of-the-art models
(the slides say the same).

## Figures

Figures below are taken from the outputs stored inside the notebooks.

**Colorization** (`Image_Colorization.ipynb`): grayscale input, model prediction, ground truth (inference cell).

![Colorization: input, prediction, ground truth](docs/colorization_inference.png)

**Colorization data pair**: grayscale input and colour target produced by the data loader.

![Colorization data loader sample](docs/colorization_dataloader.png)

**Super-resolution data pair** (`Image_Super_Resolve_Tutorial.ipynb`): low-resolution input (left) and 512x512 target (right).

![Super-resolution data loader sample](docs/superres_dataloader.png)

**Inpainting** (`Inpainting_Tutorial.ipynb`): ground truth, masked input, and the model output from the inference cell.

| Ground truth | Masked input | Prediction |
|:---:|:---:|:---:|
| ![ground truth](docs/inpainting_out1.png) | ![masked input](docs/inpainting_out2.png) | ![prediction](docs/inpainting_out3.png) |

The saved prediction shows the model only partly reconstructs the hole: the tutorial network is deliberately tiny
and trained briefly, so these outputs illustrate the pipeline rather than good inpainting quality.

## Contents

| File | Description |
|------|-------------|
| `Self-Supervised Learning.pdf` | 11-page slide deck: motivation, supervised vs self-supervised learning, colorization / inpainting / super-resolution examples, a BERT masked-word analogy, audio-visual self-supervision (in-sync vs out-of-sync pairs), and pointers to the notebooks. |
| `Image_Super_Resolve_Tutorial.ipynb` | Main, most heavily commented walk-through (data loader, model, PSNR, train/val/test, inference). |
| `Image_Colorization.ipynb` | Same pipeline with a 1-channel grayscale input and a 3-channel colour output. |
| `Inpainting_Tutorial.ipynb` | Same pipeline with a random 128x128 zeroed patch as the perturbation. |

## How to run

The notebooks carry "Open in Colab" badges that point to the original tutorial repository
([Rudrabha/SS2021-19-08-2021](https://github.com/Rudrabha/SS2021-19-08-2021)), so the intended setup is Google Colab with a GPU
runtime. Running locally is inferred from the code and untested here:

1. Install Python with `torch`, `numpy`, `opencv-python`, `matplotlib`, `tqdm` and `wget` (the first cell does `pip install wget`).
2. Open a notebook in Jupyter or Colab and run the cells top to bottom. The notebook downloads the
   [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) `images.tar.gz` and unpacks it.
3. Paths are hard-coded to `/content/IMAGE_SUPER_RESOLVE_DATA/...` (the Colab filesystem); edit `parent_folder` if running elsewhere.
4. `main()` splits the images 70 / 20 / 10 into train / val / test and trains for 100 epochs with Adam (lr 0.01).
   To keep the demo fast, the data loader keeps only the first 10 images (`image_list[:10]`); remove that slice to use the full dataset.
5. The final cell loads the saved checkpoint and plots a prediction for one image.

## Data

Images come from the Oxford-IIIT Pet dataset: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar,
"Cats and Dogs", CVPR 2012.

## Credits

Materials prepared for the CVIT Summer School on Computer Vision, IIIT Hyderabad (2021) by Seshadri Mazumder.
The slides point to Prof. Andrew Zisserman's self-supervised learning slides
(<https://project.inria.fr/paiss/files/2018/07/zisserman-self-supervised.pdf>) for further reading.

More about the author: <https://seshadri-c.github.io>
