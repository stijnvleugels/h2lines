Fit Gaussians to H2 lines in MIRI/NIRSpec spectra; calculate integrated flux, redshift maps, and rotation diagrams (temperature maps).

NOTE: if you find yourself using this code more than a handful of times, or want to spread it more widely, please email hvlx9664@leeds.ac.uk and I'll update the code to be more user-friendly. I think it's in a fair state now, but I wrote all this as I was learning a lot of new 'best-practices', so I can see a million ways to improve the whole setup now. 

Quick overview:
- cubehandler.py contains functions that operate on the full cube data (i.e., 3D images)
- handler1d.py contains functions that operate on 1D spectra extracted either from apertures, or single spaxels. This module is used to fit Gaussians and get integrated flux per line
- regridding.py contains functions to produce all the integrated flux maps for a set of transitions in one go (i.e., it calls on cubehandler and handler1d) and a subclass to perform regridding for rotation diagram creation.
- rotationdiagram.py contains functions to perform rotation diagram fits, given integrated flux data.
- the files apertures.py, blueshiftmanipulation.py, figs.py are all created specifically for the paper and HOPS315/HH26 and were to create figures/visualisations of velocity, integrated flux etc. I've kept them in this repo so you can check for inspiration but I imagine they will need lots of tweaking per object.
- interactiveplots.py and run_app.ipynb are some very neat (in my opinion) bits of code to interactively visualise the fitting results - it helps to inspect if some fits are off (and why), helps convince people (and yourself) whether your results makes sense given the data. But I did not touch this much anymore towards the end of the project, so I cannot comment on its functioning. I am happy to make this work if you would like (or just attempt to run run_app.ipynb and see what happens..)

To get started, I'd say:
- See example.ipynb for an example of how to produce the integrated flux maps only
- See WholeCube.ipynb for an example of how I created temperature maps and integrated flux maps (i.e. including the regridding step for the temperature maps, but saving the original resolution integrated flux maps).
- This should be as easy as just pointing to the right directory with your MIRI/NIRSpec files and then it will start working - it worked on 3 different objects in my case. If it doesn't work (almost) immediately, email hvlx9664@leeds.ac.uk and I'll check if I messed something up distributing. 

There will be some packages to install along the way. I suggest making an environment and then putting them all in along the way. My environment became quite bloated over time as I tried different things so I've not made a requirements.txt / .yml, sorry.