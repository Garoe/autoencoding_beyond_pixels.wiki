### Install commands
 - mkdir larsen && cd larsen
 - virtualenv venv && source venv/bin/activate
 - export PYTHONPATH=
 - pip install numpy cython scipy joblib scikit-image pillow matplotlib
 - git clone https://github.com/andersbll/cudarray.git
 - mkdir -p cudarrayInstall/lib
 - export INSTALL_PREFIX=$(pwd)/cudarrayInstall
 - export CUDA_PREFIX=/usr/local/cuda
 - export CUDNN_ENABLED=1
 - cd cudarray && make -j8 && make install
 - python setup.py install && cd ..
 - # LD_LIBRARY_PATH is needed for cudarray, consider adding to bashrc
 - export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(pwd)/cudarrayInstall/lib
 - git clone https://github.com/andersbll/deeppy.git
 - cd deeppy && python setup.py install && cd ..
 - git clone https://github.com/andersbll/autoencoding_beyond_pixels.git
 - cd autoencoding_beyond_pixels
 - python celeba_aegan.py

### Parameters used
 - Data is normalized to [-1.0, 1.0] range
 - Augmentation parameters are:
     - translation_sigma=2.00, scale_sigma=0.01, rotation_sigma=0.01,
        gamma_sigma=0.05, contrast_sigma=0.05, hue_sigma=0.01
     - mu for each is sigma^2, angle in radians, translation in pixels
 - batch size=64, max_epoch=250, n_hidden=128
 - Learning parameters, t starts at 0, lr_start=0.025, lr_stop=0.00001, gamma=0.75, 
 - `lr_t = (lr_start - ((t/max_epoch)^gamma)*(lr_start - lr_stop))/batch_num`
 - Architecture, as in the paper, but to and from z there is another fully connected layer without activation or batch norm
 - Num batches per epoch = 250, for t=0, compute gradient for 250 batches, then t=1, update learning rate and 
   compute gradients for 250 batches
 - `zloss = -0.5*np.sum((1.0+zs - zmu**2.0 - np.exp(zmu)), axis=1)`
 - `rloss = np.sum(-0.5*(x-y)**2.0 - 0.5*np.log(2*np.pi), axis=(1,2,3))`
 - `loss = -(zloss + rloss)`
 - Checked with
   - np.save('./x_data.npy', (np.array(self.pred.array), np.array(self.target.array)))
   - np.save('./z_data.npy', (np.array(self.mu.array), np.array(self.logvar.array)))
   - x, y = np.load('./x_data.npy'); zmu, zs = np.load('./z_data.npy')