
""" Simulated annealing algorithm

  For examples  of hybrid simulated annealing  MCMC algorithms 
  see:

 1. Cornish and Porter (2008) The search for massive black hole
     binaries with LISA arXIV 


 2.    Ireland, J. (2007) Simulated annealing and bayesian 
    posterior distribution analysis applied to spectral
    emission line fitting, solar physics, 243(2)    


 _________ HOW TO RUN __________________


   


"""

from __future__ import division
from __future__ import print_function
import numpy as np
import random 
import matplotlib.pyplot as plt
import pdb 

def incSingleParam(params,scale):
    """
    increment 1 randomly chosen element of param vector 
    by scaled random number 

    """
    p_sel = random.choice(params)
    p_sel_i = list(params).index(p_sel)
    p_inc = params[p_sel_i] + np.random.randn(1) * scale
    params[p_sel_i] = p_inc
    return params


def incAllParam2(params,scale):
    #increment all params by using random number and  
    # scale factor relative to size of param 
    scale_param = np.abs(params) * scale
    del_param = np.random.randn(len(params)) * scale_param
    #print 'del param'
    #print del_param
    
    return params + del_param



def incAllParam3(params,scale,T):
    #increment all params by using random number and  
    # scale factor relative to size of param , 
    # scales by temperature as well
    scale_param = np.abs(params) * scale * T
    del_param = np.random.randn(len(params)) * scale_param
    #print 'del param'
    #print del_param
    
    return params + del_param



def checkParambound(params,lower,upper):
    bparams = np.array(params)
    for i,p in enumerate(params):
        p_low = lower[i]
        p_high = upper[i]
        
        if p <= p_low:
            bparams[i] = p_low
        elif p >= p_high:
            bparams[i] = p_high

    return bparams


        
def AnnealErrorPlot(err,expr_name):
    fig = plt.figure()
    ax = plt.subplot(111)
    ax.plot(err,'k')                            
    ax.set_xlabel('Iteration',fontsize=18)
    ax.set_ylabel('Error',fontsize=18)
    ax.set_ylim([0,max(err)+1])
    ax.grid(True)
    ax.set_yscale('log')
    fig.savefig('./error_anneal_'+expr_name+'.png')
    plt.close(fig)



            

def simAnneal(loss,p0,mod_input,ydata,options):
    """

    simulated annealing based on loss functions
    with initial conditions

    based on matlab file exchange submission
    'anneal.m' by joachim vandekerckhove


    loss = errorfunction
    p0 = parameters
    options = dictionary of settings
    """
    
    # default values -> include in options dictionary
    Tinit = options['Tinit']
    minT = options['minT']
    minF = options['minF']
    cool = options['cool']
    max_consec_rejections = options['max_consec_rejections']
    max_try = options['max_try']
    max_success = options['max_success']
    lower = options['lower']
    upper = options['upper']
    verbose = options['verbose']
    #p_incr_param = options['p_incr_param']
    theta_sig = options['thetasig']

    

    # loop initialisations
    k = 1  # Bolzmann constant
    parent = np.array(p0)
    itry = 0
    success = 0
    finished = 0
    consec = 0
    T = Tinit
    initenergy = loss(parent,mod_input,ydata)
    oldenergy = initenergy
    total = 0
    all_energy = [initenergy]

    

    while not finished:
        itry += 1
        current = parent
        
        if verbose:
            print('iteration = %i' %(itry))

        # stop or decrement Temperature
        if itry >= max_try or success >= max_success:
            
            if T < minT or consec >= max_consec_rejections:
                finished = 1
                total = total + itry
                
                #print 'finished', T, consec
                #print consec

                break

            else:
                T = cool(T)  # decrement temperature
                total = total + itry
                itry = 1
                success = 1
        
        # increment parameters and recalculate energy
        #newparam = incSingleParam(current,0.05)
        #newparam = incAllParam3(current,theta_sig,T)                
        newparam = incAllParam2(current,theta_sig)


        # check params for bounds
        bnewparam = checkParambound(newparam,lower,upper)
        
        #print newparam

        # incremetn energy
        newenergy = loss(bnewparam,mod_input,ydata)
        delenergy = oldenergy - newenergy 

        if verbose:
            np.set_printoptions(precision=3,suppress=True)
            
            print('Temp: %.3f | Energy: %.3f | new energy: %.3f' %(T,
                                                                   oldenergy,
                                                                   newenergy))
            print('Proposed params ')
            print(bnewparam)
            print('Current Params ')           
            print(parent)
            print('Success count: %i' %success)
            print('Reject count: %i' %consec)
            print('metropolis numb: %.2f' %float(np.exp(delenergy / (k*T))))
            print()


        # low error limit
        if newenergy < minF:
            parent = bnewparam
            oldenergy = newenergy
            all_energy.append(oldenergy)
            break


        # new error is smaller than old error
        if delenergy > 1e-6:
            parent = bnewparam
            oldenergy = newenergy
            success += 1
            consec = 0
            
        # Metropolis algorithm
        else:
            if np.random.rand() < np.exp(delenergy / (k*T)):
                parent = bnewparam
                oldenergy = newenergy
                success += 1
            else:
                consec += 1

        
        

        # output error
        all_energy.append(oldenergy)
        #print newenergy


    return parent, all_energy
        

########### Adaptive annealing ##################
########### Adaptive annealing ##################
########### Adaptive annealing ##################

def updateCov(param_vec,S,alpha,omega):
    # busetti, simulated annealing overview
    X = np.cov(param_vec.transpose())
    return (1- alpha) * S + alpha * omega * X


def updateParamCov(params,S):
    """ 
    update parameter vector based on covariance of
    path followed, see: 
       Busetti, simulated annealing overview
    """
    Q = np.linalg.cholesky(S)
    u = np.random.randn(len(params))
    return params + np.dot(Q,u)


def updateParamCov2(params,S,lower,upper):
    """ 
    update parameter vector based on covariance of
    path followed, see: 
       Busetti, simulated annealing overview
    """
    
    in_bound = False
    while not(in_bound) :
        Q = np.linalg.cholesky(S)
        u = np.random.randn(len(params))
        new_param =  params + np.dot(Q,u)

        test_in_bound = 0
        for i,p in enumerate(new_param):
            p_low = lower[i]
            p_high = upper[i]
            if (p >= p_low) & (p <= p_high):
                test_in_bound += 1
        if test_in_bound == len(params):
            in_bound = True

    return new_param

def simAnnealAdapt(loss,p0,mod_input,ydata,options,plot=None):
    """

    simulated annealing with adaptation based on loss functions
    with initial conditions

    based on matlab file exchange submission
    'anneal.m' by joachim vandekerckhove
    and adaption based on:
      Busetti, Simulated annealing overview
       

    loss = errorfunction
    p0 = parameters
    options = dictionary of settings
    """
    
    # default values -> include in options dictionary
    Tinit = options['Tinit']
    minT = options['minT']
    minF = options['minF']
    cool = options['cool']
    max_consec_rejections = options['max_consec_rejections']
    max_try = options['max_try']
    max_success = options['max_success']
    lower = options['lower']
    upper = options['upper']
    verbose = options['verbose']
    #p_incr_param = options['p_incr_param']
    theta_sig = options['thetasig']

    

    # loop initialisations
    k = 1  # Bolzmann constant
    parent = np.array(p0)
    itry = 0
    success = 0
    finished = 0
    consec = 0
    T = Tinit
    initenergy = loss(parent,mod_input,ydata)

    oldenergy = initenergy
    total = 0
    all_energy = [initenergy]


    # adaptive annealing parameters
    #St = np.zeros([len(theta_sig),len(theta_sig)])
    alpha = 0.5  #adaption parameter 1
    omega = 1    #adaption parameter 2
    all_params = []  # for covariance matrix step size
    St = np.diag(theta_sig) # initial guess at covariance matrix


    while not finished:
        itry += 1
        current = parent
        
        all_params.append(current)

        if verbose:
            print('iteration = %i' %(itry))

        # stop or decrement Temperature
        if itry >= max_try or success >= max_success:
            
            if T < minT or consec >= max_consec_rejections:
                finished = 1
                total = total + itry
                
                break

            else:
                
                # decrement temperature
                T = cool(T)  
                
                # Calculate new covariance for adaptation scheme
                param_vec = np.array(all_params)
                St = updateCov(param_vec,St,alpha,omega)

                total = total + itry
                itry = 1
                success = 1
        
        # increment parameters and recalculate energy
        bnewparam = updateParamCov2(current,St,lower,upper)


        # check params for bounds
        #bnewparam = checkParambound(newparam,lower,upper)
        
        #print newparam

        # incremetn energy
        newenergy = loss(bnewparam,mod_input,ydata)
        delenergy = oldenergy - newenergy 

        if verbose:
            np.set_printoptions(precision=3,suppress=True)
            
            print('Temp: %.3f | Energy: %.3f | new energy: %.3f' %(T,
                                                                   oldenergy,
                                                                   newenergy))
            print('Proposed params ')
            print(bnewparam)
            print('Current Params ')           
            print(parent)
            print('Variance: ')
            print(St.diagonal())
            print('Success count: %i' %success)
            print('Reject count: %i' %consec)
            print('metropolis numb: %.2f' %float(np.exp(delenergy / (k*T))))
            print() 

        # low error limit
        if newenergy < minF:
            parent = bnewparam
            oldenergy = newenergy
            all_energy.append(oldenergy)
            break


        # new error is smaller than old error
        if delenergy > 1e-6:
            parent = bnewparam
            oldenergy = newenergy
            success += 1
            consec = 0

            if plot is not None:
                plot(bnewparam,mod_input)
            
        # Metropolis algorithm
        else:
            if np.random.rand() < np.exp(delenergy / (k*T)):
                parent = bnewparam
                oldenergy = newenergy
                success += 1
                if plot is not None:
                    plot(bnewparam,mod_input)
            else:
                consec += 1

        
        

        # output error
        all_energy.append(oldenergy)
        #print newenergy


    return parent, all_energy, all_params       
