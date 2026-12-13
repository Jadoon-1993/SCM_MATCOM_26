# -*- coding: utf-8 -*-
"""
Created on Tue Mar 11 15:13:24 2025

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
from prettytable import PrettyTable


meu=1
N=1024
T=1
h_1024=T/N
def t_1024(i):
    return i*h_1024

def inter_pol_points_1024(i,j):
    return t_1024(i)+tau_j(j)*h_1024

m=2
T=1
beta=1/2
beta1=1/7
beta2=1/11
beta_n=[beta1,beta2]

# Collocation parameters

def tau_j(n):
    if n == 0:
        return 0.25
    elif n==1:
        return 0.75


# No of terms on L.H.S

nu = len(beta_n)

# step size

def h(x):
    return T/x

# Nodal points

def t(i,x):
    return i*h(x)

# Interpolation points

def inter_pol_points(i,j,x):
    return t(i, x) + tau_j(j)*h(x)

# Variable coefficients

def b(k,t):
    if k==0:
        return t**(11/4)+0.9
    else:
        return t**(17/6)*np.cos(t)

# Core function

def phi(x, k):
    return (1/math.gamma(beta-beta_n[k])) * (1 - x)**(beta - beta_n[k] - 1) * x**(-beta)

# Non homogeneous term

def f(t):
    return (1/10)*t**(29/10)*np.sin(t) + (1/40)*np.cos(t)


# Lagrange basis functions corresponding to collocation paramters

def Lj(x, j, tau_j):
    Lj = 1
    for k in range(m):
            if j != k:
                Lj *= (x - tau_j(k))/(tau_j(j) - tau_j(k))
    return Lj


# D^{i,i}_{j,k}

# product of variabel coefficients and core functions

def PHI_Coeff_Matrix_1024(x,i,j):
    sum = 0
    for k in range(nu):
        sum += b(k,inter_pol_points_1024(i, j))*phi(x, k)
    return sum

def dijk_1024(i,j,k):
    integrand1 = lambda x :PHI_Coeff_Matrix_1024(x,i,j)*Lj((i+tau_j(j))*x-i,k,tau_j)
    return quad(integrand1, i/(i+tau_j(j)),1)[0]



def d01k(k):
    integrand2 = lambda x: phi(x)
    return quad(integrand2, 0, 1)[0]

  
def diljk_1024(i,l,j,k):
    integrand3 = lambda x: PHI_Coeff_Matrix_1024(x,i,j)*Lj((i+tau_j(j))*x-l, k, tau_j)
    return quad(integrand3, l/(i+tau_j(j)), (l+1)/(i+tau_j(j)))[0]

# Code for system of linear equations

vn1024=[]
for i in range(N):
    A_1024=np.zeros((m,m))
    for j in range(m):
        for k in range(m):
            if i==0:
                if j==k:
                    A_1024[j,k]=meu-dijk_1024(i, j, k)
                else:
                    A_1024[j,k]=-dijk_1024(i, j, k)
            else:
                for j in range(m):
                    for k in range(m):
                        if j==k:
                            A_1024[j,k]=meu-dijk_1024(i, j, k)
                        else:
                            A_1024[j,k]=-dijk_1024(i, j, k)
        
    #print("A=", A)
    

    
    B_1024=np.zeros((m,1))
    for j in range(m):
        if i==0:
            B_1024[j,0]=f(inter_pol_points_1024(i, j))
        else:
            B_1024[j,0]=f(inter_pol_points_1024(i, j))
            for l in range(i):
                for k in range(m):
                    B_1024[j,0] += diljk_1024(i,l,j,k)*vn1024[l][k]
                    

    #print("B=", B)



    vn_1024=np.linalg.solve(A_1024, B_1024)
    vn_1024=vn_1024.flatten()
    vn1024.append(vn_1024)
        
        
    #print("vn=", vn1)
    #print(vn)

# solution of cordial integral equation for each sub interval

def v_approx_sol_IE_1024(x,i):
    sum = 0
    for k in range(m):
        sum += vn1024[i][k]*Lj((x/h_1024)-i, k, tau_j)
    return sum


def u_approx_SFDE_1024(x,i):
    if i == 0:
        if t_1024(i) == x:
            return 0
        elif t_1024(i) < x <= t_1024(i+1):
            # Define integrand function for first interval
            def integrand_0_interval(s):
                return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE_1024(s, i)
            
            return quad(integrand_0_interval, t_1024(i), x)[0]

    elif i > 0:

        if t_1024(i) < x <= t_1024(i+1):
            sum1 = 0

            # Define the integrand function A for summation over previous intervals
            def integrandA(s, k):
                return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE_1024(s, k)

            # Compute summation over previous intervals
            for k in range(i):
                sum1 += quad(integrandA, t_1024(k), t_1024(k+1), args=(k,))[0]

            # Define the integrand function B for the current interval
            def integrandB(s):
                return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE_1024(s, i)

            # Compute integral over the current interval
            integral = quad(integrandB, t_1024(i), x)[0]

            return sum1 + integral
    else:
        return None
    





#%%
MM = [2**(j) for j in range(2,9)]

# Elements of coefficient matrix

# product of variabel coefficients and core functions

def PHI_Coeff_Matrix(x,i,j,M):
    sum = 0
    for k in range(nu):
        sum += b(k,inter_pol_points(i, j, M))*phi(x, k)
    return sum

def dijk(i,j,k,M):
    integrand1 = lambda x :PHI_Coeff_Matrix(x,i,j,M)*Lj((i+tau_j(j))*x-i,k,tau_j)
    return quad(integrand1, i/(i+tau_j(j)),1)[0]

# Elements of Non homogeneous matrix

def diljk(i,l,j,k,M):
    integrand3 = lambda x: PHI_Coeff_Matrix(x,i,j,M)*Lj((i+tau_j(j))*x-l, k, tau_j)
    return quad(integrand3, l/(i+tau_j(j)), (l+1)/(i+tau_j(j)))[0]


# Code for system of linear equations

Max_of_Error= []
for M in MM:
    vn=[]
    for i in range(M):
        A_Scm=np.zeros((m,m))
        for j in range(m):
            for k in range(m):
                if i==0:
                    if j==k:
                        A_Scm[j,k]=meu-dijk(i, j, k, M)
                    else:
                        A_Scm[j,k]=-dijk(i, j, k, M)
                else:
                    for j in range(m):
                        for k in range(m):
                            if j==k:
                                A_Scm[j,k]=meu-dijk(i, j, k, M)
                            else:
                                A_Scm[j,k]=-dijk(i, j, k, M)
            
        #print("A=", A)
        
    
        
        B_Scm=np.zeros((m,1))
        for j in range(m):
            if i==0:
                B_Scm[j,0]=f(inter_pol_points(i, j, M))
            else:
                B_Scm[j,0]=f(inter_pol_points(i, j, M))
                for l in range(i):
                    for k in range(m):
                        B_Scm[j,0] += diljk(i,l,j,k,M)*vn[l][k]
                        
    
        #print("B=", B)
    
    
    
        vn1=np.linalg.solve(A_Scm, B_Scm)
        vn1=vn1.flatten()
        vn.append(vn1)
            
            
        #print("vn=", vn1)
        #print(vn)
    
    # solution of cordial integral equation for each sub interval
    
    def v_approx_sol_IE(x,i,M):
        sum = 0
        for k in range(m):
            sum += vn[i][k]*Lj((x/h(M))-i, k, tau_j)
        return sum
    
    
    
    def u_approx_SFDE(x,i,M):
        if i == 0:
            if t(i, M) == x:
                return 0
            elif t(i, M) < x <= t(i+1, M):
                # Define integrand function for first interval
                def integrand_0_interval(s):
                    return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE(s, i, M)
                
                return quad(integrand_0_interval, t(i, M), x)[0]
    
        elif i > 0:
            if t(i, M) == x:
                def integrand_Nth_interval(s):
                    return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE(s, k, M)
    
                sum_integrals = 0
                for k in range(i):
                    sum_integrals += quad(integrand_Nth_interval, t(k,M), t(k+1,M))[0]
    
                return sum_integrals
    
            elif t(i, M) < x <= t(i+1, M):
                sum1 = 0
    
                # Define the integrand function A for summation over previous intervals
                def integrandA(s, k):
                    return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE(s, k, M)
    
                # Compute summation over previous intervals
                for k in range(i):
                    sum1 += quad(integrandA, t(k, M), t(k+1, M), args=(k,))[0]
    
                # Define the integrand function B for the current interval
                def integrandB(s):
                    return (1/math.gamma(beta)) * (x - s)**(beta - 1) * s**(-beta) * v_approx_sol_IE(s, i, M)
    
                # Compute integral over the current interval
                integral = quad(integrandB, t(i, M), x)[0]
    
                return sum1 + integral
        else:
            return None
    
    
    
    
    def points(i,j,x):
        return t(i, x) + (j/100)*h(x)
    
    # for i in range(M):
    #    for j in range(101):
    #        print(f"points_{i,j,M}=", points(i,j,M))
    
    # xi=[points(i, j, M) for i in range(M) for j in range(3)]
    # print("xi=", xi)
    
    u_N = []
    for i in range(M):
        for j in range(101):
            value = u_approx_SFDE(points(i,j,M),i,M)
            if value is not None:
                u_N.append(value)
    
    # print('Approx_solun=', u_N)
    
    u_ext = []
    for i in range(M):
        for j in range(101):
            for k in range(N):
                    U_Ext = u_approx_SFDE_1024(points(i,j,M),k)
                    if U_Ext is not None:
                        u_ext.append(U_Ext)
    
    # print('Exact_solun=', u_ext)
    
    error=[]
    for i in range(len(u_ext)):
        for j in range(len(u_N)):
            if i==j:
                error1=u_ext[i]-u_N[j]
                error.append(error1)
        
    #print(error)
    
    E=max(abs(e) for e in error)
    
    Max_of_Error.append(E)
        
    print(f"Max of Error at {M}=", E)

#%%


# Max_of_Error = [8.16e-1, 2.46e-1, 5.85e-2, 1.37e-2, 2.97e-3, 5.43e-4, 6.62e-5]

# Conversion of each Error in scientific notation

Sci_Not_Max_of_Errors=[f'{i : .10e}' for i in Max_of_Error]


Ratio_of_Max_Errors=[]
for i in range(len(Max_of_Error)-1):
    result_of_ratio_of_Error = round(Max_of_Error[i]/Max_of_Error[i+1],3)
    Ratio_of_Max_Errors.append(result_of_ratio_of_Error)
    
table=PrettyTable()
table.field_names=['N', 'Max_of_Error', 'Ratio_of_Max_Errors']

max_length = max(len(MM), len(Sci_Not_Max_of_Errors), len(Ratio_of_Max_Errors))
Ratio_of_Max_Errors.insert(0, '-')

for i in range(max_length):
    table.add_row([MM[i], Sci_Not_Max_of_Errors[i], Ratio_of_Max_Errors[i]])
    
print(table)

# Latex format of table
latex_table = table.get_latex_string()
print(latex_table)










        
