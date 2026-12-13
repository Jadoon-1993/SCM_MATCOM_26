# -*- coding: utf-8 -*-
"""
Created on Mon Nov  4 22:50:02 2024

@author: gulam
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import quad, dblquad, tplquad
import math
import sympy as sp
from sympy import symbols, simplify, Poly
from tabulate import tabulate




#                                               Code for the Lebesgue constant through graph



# Define symbolic variable
x = sp.symbols('x', real=True)

# Define the nodes tau_j

tau1 = 0.1
tau2=0.4
tau3 = 0.9

tau_j = [tau1,tau2,tau3]  # Example nodes for the Lagrange polynomials

# Define the number of basis functions

m = len(tau_j)

# Define the Lagrange basis polynomial L_j(x)
def Lj_tau(x, j, tau_j):
    Lj = 1
    for k in range(m):
        if j != k:
            Lj *= (x - tau_j[k]) / (tau_j[j] - tau_j[k])
    return Lj

# Define the absolute value of each Lagrange polynomial as a piecewise function
def abs_Lj_tau(x, j, tau_j):
    Lj = Lj_tau(x, j, tau_j)  # Calculate the Lagrange polynomial
    return sp.Piecewise((Lj, Lj >= 0), (-Lj, Lj < 0))



# Sum up the absolute values with individual branches
def sum_abs_Lj_tau(x, tau_j):
    return sp.simplify(sum(abs_Lj_tau(x, j, tau_j) for j in range(m)))

# Calculate the sum of absolute values as a piecewise expression
sum_abs_Lj = sum_abs_Lj_tau(x, tau_j)
plt_sum_abs_Lj = sp.lambdify(x, sum_abs_Lj)

t_val=np.linspace(0,tau_j[m-1],1000)
y_val=plt_sum_abs_Lj(t_val)

   
plt.figure(figsize=(8,5))
plt.plot(t_val, y_val, label='sum of the absolute lagrange basis polynomials')
plt.xlabel('t')
plt.ylabel('Absolute sum of Lagrange basis Polynomials')
plt.title(fr'$Collocation \; parameters = {tau_j}$') 
plt.legend()
plt.grid(True)
plt.show()

#%%


                                                            # Applicability condition
                                                            
                                                            
meu=1

beta = 4/5
beta1 = 2/5
# beta2 = 1/25
beta_n = [beta1]



# No of Terms

nu = len(beta_n)                                                          
                                                            
i_0 = 10

# Variable coefficients1

def b(nu, t):
    if nu == 0:
        return t**(11/3) + 0.7

    
    
# core functions

def core(x, k):
    return (1/math.gamma(beta-beta_n[k]))*(1-x)**(beta-beta_n[k]-1)*x**(-beta)

# To calculate i_0 in the Applicability condition for collocation paramters {1/4,3/4}

def Appl_int(z):
    def integrand_2(x):
        sum = 0
        for r in range(nu):
            sum += (2.2)*abs(b(r,0))*abs(core(x,r))
        return sum
    return quad(integrand_2,z/(z+tau_j[m-1]),1)[0]


for i in range(1,i_0):
    while Appl_int(i) < 1:
        print(fr'l = {i}, Appl_inte({i}) = {Appl_int(i):.6f}$')
        break
    else:
        print(f'i = {i}, Appl_int({i}) = {Appl_int(i):.6f}')
        
    
# Check the Applicability condition for i=1,2,...,i_0

def dijk(i, j, k):
    def integrand_A(x):
        sum = 0
        for r in range(nu):
            sum += b(r,0)*core(x,r)*Lj_tau((i+tau_j[j])*x-i, k, tau_j)
        return sum
    # x=symbols('x')
    # print(f"integrand_A(x)_{i}=", simplify(integrand_A(x)))
    return quad(integrand_A, i/(i+tau_j[j]), 1)[0]

# Coefficient matrix

for i in range(1,i_0):
    A_coeff_matrix=np.zeros((m,m))
    for j in range(m):
        for k in range(m):
            if j==k:
                A_coeff_matrix[j,k] = meu - dijk(i, j, k)
            else:
                A_coeff_matrix[j,k] = -dijk(i, j, k)
                
    # print(f"A_coeff_matrix_{i}=", A_coeff_matrix)
                
    Appl_cond=np.linalg.det(A_coeff_matrix)
    print(f"i = {i}, D_({i})= {Appl_cond:.6f}")
    
# Existence and Uniqueness of solution

def r(q):
    sum = 0
    for k in range(nu):
        sum += b(k,0)*(math.gamma(q-beta+1)/math.gamma(q-beta_n[k]+1))
    return sum


for q in range(m+1):
    print(f"r_({q}) = {r(q):.6f}")
    





























































