from __init__ import * 

class MySVM :
    def __init__(self, lr=1e-2, epochs=100, C=1.0, tol=1e-5, random_state = 24521578, kernal=None):
        self.lr = lr 
        self.epochs = epochs
        self.weights = None 
        self.C = C 
        self.tol = tol 
        self.random_state = random_state

    def forward(self, X : np.ndarray) : 
        print(X.shape)
        print(self.weights.shape)
        return X @ self.weights.T 

    def fit(self, X : np.ndarray, y : np.ndarray) :
        rng = np.random.default_rng(self.random_state)  
        rows, cols = X.shape 
        X_bias = np.c_[np.ones((rows, 1)), X] 
        self.weights= rng.normal(scale=0.01, size=cols + 1)
        self.weights[0] = 1 

        pbar = tqdm(range(self.epochs), desc="Training Images")
        
        prev_loss = None
        for epoch in pbar : 
            # forward pass
            y_hat = self.forward(X_bias)
            
            # masking
            margins = y * y_hat 
            mask = margins < 1.0
            
            # gradient
            dW = self.weights.copy() - self.C * (X_bias[mask] * y[mask, None]).sum(axis=0)

            # update
            self.weights -= self.lr * dW

            # calculate loss
            loss = self.hinge_loss(y, y_hat)
            pbar.set_postfix(loss=loss)

            # early break due to convergence
            if abs(prev_loss - loss) < self.tol: 
                print("Model has converged early!")
                break 
            
            # set previous loss
            prev_loss = loss
        
        return self 
    
    def predict(self, X) : 
        return np.where(self.forward(X) >= 0.0, 1, -1)

    def hinge_loss(self, y, y_hat) : 
        return  1/2 * (self.weights @ self.weights.T) + self.C * np.maximum(0, (1 - y_hat @ y) @ (1 - y_hat @ y).T)

    def plot_lr_curve(self) : 
        pass 


