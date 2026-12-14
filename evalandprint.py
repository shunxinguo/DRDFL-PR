import enum
import numpy as np
import torch
     
def evalandprint(args, algclass, test_loaders, a_iter, data_global_test):
    # evaluation on training data
    tests,baltest = [],[]
    for client_idx in range(args.n_domains):
        atest_loss, atest_acc, abal_acc = algclass.client_eval(client_idx, test_loaders[client_idx], 1)
        tests.append(atest_acc)
        baltest.append(abal_acc)
        if args.iters % 10 == 0:
            print(
            f'Round-{a_iter}| TSite-{client_idx:02d} | ATest Loss: {atest_loss:.4f} | ATest Acc: {atest_acc:.4f}| ATest bal_Acc: {abal_acc:.4f}')
    print(f'alg: {args.alg}')
    print(f'testaccs-average{np.mean(tests)}')
    print(f'BalAcc-average{np.mean(baltest)}')

    
    globals_test, glo_bal_acc = [], []
    for client_idx in range(args.n_domains):
            g_test_loss, g_test_acc, g_bal_acc = algclass.client_eval(
                client_idx, data_global_test, 0)
            globals_test.append(g_test_acc)
            glo_bal_acc.append(g_bal_acc)
            if args.iters % 10 == 0:
                print(
                f' global-Site-{client_idx:02d} | global-Test Loss: {g_test_loss:.4f} | global-Test Acc: {g_test_acc:.4f}| global-bal Acc: {g_bal_acc:.4f}')
    print(f'global-average-Site-{np.mean(globals_test)}')   
    print(f'global-balance-Site-{np.mean(glo_bal_acc)}')   
    
    return np.mean(tests),np.mean(baltest), np.mean(globals_test),np.mean(glo_bal_acc)