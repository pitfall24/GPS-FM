#
# testing performance of different optimizers
# 'gpsfm.py' used to be called 'new_test.py' by the way
#

# further optimizer testing
case "$1" in
  1)
    timeout --signal=QUIT 1h python new_test.py --max-epochs 20 --max-batches 500   --gpu-num 1 --tag opt_test --offset  0.0    --B1-sign plus  --opt LBFGS
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 1 --tag opt_test --offset  0.0    --B1-sign plus  --opt Adam
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 1 --tag opt_test --offset  0.0    --B1-sign plus  --opt Rprop # DO AGAIN?
    timeout --signal=QUIT 7h python new_test.py --max-epochs 15 --max-batches 10000 --gpu-num 1 --tag opt_test --offset  0.0    --B1-sign plus  --opt AdamW
    ;;
  2)
    timeout --signal=QUIT 1h python new_test.py --max-epochs 20 --max-batches 500   --gpu-num 2 --tag opt_test --offset -4125.0 --B1-sign minus --opt LBFGS
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 2 --tag opt_test --offset -4125.0 --B1-sign minus --opt Adam
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 2 --tag opt_test --offset -4125.0 --B1-sign minus --opt Rprop
    timeout --signal=QUIT 7h python new_test.py --max-epochs 15 --max-batches 10000 --gpu-num 2 --tag opt_test --offset -4125.0 --B1-sign minus --opt AdamW
    ;;
  3)
    timeout --signal=QUIT 1h python new_test.py --max-epochs 20 --max-batches 500   --gpu-num 3 --tag opt_test --offset  4125.0 --B1-sign minus --opt LBFGS
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 3 --tag opt_test --offset  4125.0 --B1-sign minus --opt Adam
    timeout --signal=QUIT 3h python new_test.py --max-epochs 15 --max-batches 5000  --gpu-num 3 --tag opt_test --offset  4125.0 --B1-sign minus --opt Rprop
    timeout --signal=QUIT 7h python new_test.py --max-epochs 15 --max-batches 10000 --gpu-num 3 --tag opt_test --offset  4125.0 --B1-sign minus --opt AdamW
    ;;
esac

# optimizer testing
# case "$1" in
#   1)
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 0.0 --B1-sign plus --opt SGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 0.0 --B1-sign plus --opt SGD-mom
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 0.0 --B1-sign plus --opt SGD-nes

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset -1000.0 --B1-sign minus --opt SGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset -1000.0 --B1-sign minus --opt SGD-mom
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset -1000.0 --B1-sign minus --opt SGD-nes

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 1000.0 --B1-sign minus --opt SGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 1000.0 --B1-sign minus --opt SGD-mom
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 1 --tag opt_test --offset 1000.0 --B1-sign minus --opt SGD-nes
#     ;;
#   2)
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 0.0 --B1-sign plus --opt LBFGS
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 0.0 --B1-sign plus --opt Adagrad
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 0.0 --B1-sign plus --opt RMSprop

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset -1000.0 --B1-sign minus --opt LBFGS
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset -1000.0 --B1-sign minus --opt Adagrad
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset -1000.0 --B1-sign minus --opt RMSprop

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 1000.0 --B1-sign minus --opt LBFGS
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 1000.0 --B1-sign minus --opt Adagrad
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 2 --tag opt_test --offset 1000.0 --B1-sign minus --opt RMSprop
#     ;;
#   3)
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 0.0 --B1-sign plus --opt Rprop
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 0.0 --B1-sign plus --opt ASGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 0.0 --B1-sign plus --opt Adam

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset -1000.0 --B1-sign minus --opt Rprop
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset -1000.0 --B1-sign minus --opt ASGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset -1000.0 --B1-sign minus --opt Adam

#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 1000.0 --B1-sign minus --opt Rprop
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 1000.0 --B1-sign minus --opt ASGD
#     timeout --signal=QUIT 1h python new_test.py --max-epochs 15 --max-batches 1000 --gpu-num 3 --tag opt_test --offset 1000.0 --B1-sign minus --opt Adam
#     ;;
# esac
