# Camble

>The ultimate calculator gamble
> Gets answer right 99% of the time, within 5% error (technically usable in most school exams\*)

## Background
It's a small multi-layer perceptron (MLP) that approximates simple arithmetic (+ − × ÷) two numbers at a time. (Zero non-representable)
It does so by tokenizing the numbers into their $`log_{10}`$ value and the sign as a binary value. This enables it to calculate very large numbers (positive or negative) to a high degree of relative accuracy.

## Running

All relevant files for you to run are directly in `/run`. You can train the model with:

```sh
python run/train.py
```

And then run the model with
```sh
python run/calculator.py
```

## Findings

After running the hyperparameter sweep (`run/sweep.py`) on a laptop CPU for about a day the following was found, and the optimal values are the default ones in the `run/train.py` file. The full results can be found in `results/`:

- The highest indicator of the loss function is the step amount. 
- Batch size does not matter much for batches of size 64-512
- Epoch matters insofar as it adds more steps amount
- No overfitting has been found for the models sizes that I have tested (up to 512^6 internal layers) for dataset sizes larger than 1e5.
- The sine-based learning-rate reduction has been found to be more effective than fixed rate as that would either waste batches at the start if too small, or be erratic towards the end if too large.
- It works best for multiplication and division probably because in log-space those operations are sums. It struggles a bit more with addition and subtraction but it is close enough for most scenarios.
- It cannot extrapolate to numbers orders of magnitude larger than the ones it was trained on, at least not for the sizes that were tested.
- The training does not seem to benefit much from parallelism. This has been tested both on a low and high-end GPUs. The optimal parallelism is usually 1 or 2 threads.

## AI Disclosure
Even though the design has been made by myself, an LLM (DeepSeek V4.1 Flash 1017) has been used to generate the bulk of the code. I've tried cleaning it up several times, but it's still a mess. The total cost of this project in tokens has been ~$4.

The purpose of this project was not to code in Python but to learn the concepts of machine learning at a lower level and it has allowed me to do that in a short period of time.

---
\* So long as they do not involve more than one calculation. Use at your own risk. No warranty. Pls don't sue me.
