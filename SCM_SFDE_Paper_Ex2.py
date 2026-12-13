# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 15:18:21 2026

@author: gulam
"""


import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import quad, dblquad, tplquad
import math
import sympy as sp
from sympy import symbols, simplify, Poly
from tabulate import tabulate
from prettytable import PrettyTable

start = time.perf_counter()


meu=1
NN=[2**(j) for j in range(2,11)]
m=3
T=1
beta = 4/5
beta1 = 2/5
# beta2 = 1/25
beta_n = [beta1]


# Degree/Power of exact solution

Pow=10/3


# Collocation paramters

def tau_j(n):
    if n == 0:
        return 0.1
    elif n==1:
        return 0.6
    elif n == 2:
        return 0.9

# No of terms on L.H.S

nu = len(beta_n)


# Exact Solution

def u(x):
    return x**(Pow)

# Variable coefficients

def b(nu, t):
    if nu == 0:
        return t**(11/3) + 0.7

# Core function

def phi(x,k):
    return (1/math.gamma(beta-beta_n[k]))*(1-x)**(beta-beta_n[k]-1)*x**(-beta)

# Non homogeneous term

def v(t):
    return ((math.gamma(Pow+1))/(math.gamma(Pow-beta+1)))*t**(Pow)


def V_beta(t):
    sum = 0
    for r in range(nu):
        sum += b(r, t)*((math.gamma(Pow+1))/(math.gamma(Pow-beta_n[r]+1)))*t**(Pow)
    return sum



def f(x):
    return v(x)-V_beta(x)

# step size

def h(N):
    return T/N

# Nodal Points

def t(i,N):
    return i*h(N)

# Interpolation Points

def inter_pol_points(i,j,N):
    return i*h(N) + tau_j(j)*h(N)


# Lagrange basis functions corresponding to collocation paramters

def Lj(x, j, tau_j):
    Lj = 1
    for k in range(m):
            if j != k:
                Lj *= (x - tau_j(k))/(tau_j(j) - tau_j(k))
    return Lj


# product of variabel coefficients and core functions

def PHI_Coeff_Matrix(x,i,j,N):
    sum = 0
    for k in range(nu):
        sum += b(k,inter_pol_points(i, j, N))*phi(x, k)
    return sum

def dijk(i,j,k,N):
    integrand1 = lambda x :PHI_Coeff_Matrix(x,i,j,N)*Lj((i+tau_j(j))*x-i,k,tau_j)
    return quad(integrand1, i/(i+tau_j(j)),1)[0]



def d01k(k):
    integrand2 = lambda x: phi(x)
    return quad(integrand2, 0, 1)[0]

  
def diljk(i,l,j,k,N):
    integrand3 = lambda x: PHI_Coeff_Matrix(x,i,j,N)*Lj((i+tau_j(j))*x-l, k, tau_j)
    return quad(integrand3, l/(i+tau_j(j)), (l+1)/(i+tau_j(j)))[0]

# Code for system of linear equations

Max_of_Error=[]
for N in NN:
    vn=[]
    for i in range(N):
        A=np.zeros((m,m))
        for j in range(m):
            for k in range(m):
                if i==0:
                    if j==k:
                        A[j,k]=meu-dijk(i, j, k, N)
                    else:
                        A[j,k]=-dijk(i, j, k, N)
                else:
                    for j in range(m):
                        for k in range(m):
                            if j==k:
                                A[j,k]=meu-dijk(i, j, k, N)
                            else:
                                A[j,k]=-dijk(i, j, k, N)
            
        #print("A=", A)
        
    
        
        B=np.zeros((m,1))
        for j in range(m):
            if i==0:
                B[j,0]=f(inter_pol_points(i, j, N))
            else:
                B[j,0]=f(inter_pol_points(i, j, N))
                for l in range(i):
                    for k in range(m):
                        B[j,0] += diljk(i,l,j,k,N)*vn[l][k]
                        
    
        #print("B=", B)
    
    
    
        vn1=np.linalg.solve(A, B)
        vn1=vn1.flatten()
        vn.append(vn1)
            
            
        #print("vn=", vn1)
        #print(vn)
    
    # solution of cordial integral equation for each sub interval
    
    def v_approx_sol_IE(x,i,N):
        sum = 0
        for k in range(m):
            sum += vn[i][k]*Lj((x/h(N))-i, k, tau_j)
        return sum
    
    
    def u_approx_SFDE(x,i,N):
        if i==0 and t(i,N) == x:
            return 0
        elif i==0 and t(i, N) < x <= t(i+1, N):
            integrand_0_interval = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, i, N)
            return quad(integrand_0_interval, t(i,N), x)[0]
        elif i > 0 and t(i, N) == x:
            integrand_Nth_interval = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, k, N)
            sum = 0
            for k in range(i):
                sum += quad(integrand_Nth_interval, t(k, N), t(k+1, N))[0]
            return sum
        elif i > 0 and t(i,N) < x <= t(i+1,N):
            integrandA = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,k,N)
            integrandB = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,i,N)
            sum1 = 0
            for k in range(i):
                sum1 += quad(integrandA, t(k,N), t(k+1,N))[0]
        
            integral = quad(integrandB, t(i,N), x)[0]
        
            return sum1 + integral
        else:
           return None
        
    def points(i,j,N):
        return i*h(N) + (j/100)*h(N)
    
    # for i in range(N):
    #     for j in range(3):
    #         print(f"ref_points_{i,j,N}=", points(i, j, N))
    
    
    
    u_N = []
    for i in range(N):
        for j in range(101): 
            value = u_approx_SFDE(points(i, j, N),i,N)
            if value is not None:
                u_N.append(value)
    
    # print('Approx_sol=', u_N)
    
    u_ext = []
    for i in range(N):
        for j in range(101):
            U_Ext = u(points(i, j, N))
            u_ext.append(U_Ext)
    
    # print('Exact_sol=', u_ext)
    
    error=[]
    for i in range(len(u_ext)):
        for j in range(len(u_N)):
            if i==j:
                error1 = u_ext[i]-u_N[j]
                error.append(error1)
        
    #print(error)
    
    E=max(abs(e) for e in error)
    
    Max_of_Error.append(E)

    print(f"Max of Error at {N}=", Max_of_Error)

#%%

# Conversion of each Error in scientific notation

NN=[2**(j) for j in range(2,9)]

Sci_Not_Max_of_Errors=[f'{i : .10e}' for i in Max_of_Error]


Ratio_of_Max_Errors=[]
for i in range(len(Max_of_Error)-1):
    result_of_ratio_of_Error = round(Max_of_Error[i]/Max_of_Error[i+1],2)
    Ratio_of_Max_Errors.append(result_of_ratio_of_Error)
    
table=PrettyTable()
table.field_names=['N', 'Max_of_Error', 'Ratio_of_Max_Errors']

max_length = max(len(NN), len(Sci_Not_Max_of_Errors), len(Ratio_of_Max_Errors))
Ratio_of_Max_Errors.insert(0, '-')

for i in range(max_length):
    table.add_row([NN[i], Sci_Not_Max_of_Errors[i], Ratio_of_Max_Errors[i]])
    
# print(table)

# Latex format of table
latex_table = table.get_latex_string()
print(latex_table)


#%%

NN=[2**(j) for j in range(2,9)]

xx = [1/N for N in NN]


x = [math.log(n) for n in xx]

yy = [2.56e-2, 6.17e-3, 1.47e-3, 3.54e-4, 8.59e-5, 2.10e-5, 5.18e-6]
yy_1 = [6.07e-3, 6.76e-4, 7.53e-5, 8.38e-6, 9.34e-7, 1.03e-7, 1.14e-8]

y = [math.log((m)) for m in yy]

y_1 = [math.log(t) for t in yy_1]



z = [3*a-11 for a in x]


plt.plot(x, y, label = r'Numerical results for m = 2', marker = 'o')
plt.plot(x, z, label= 'Line with slope 3', marker = 'o')
plt.plot(x, y_1, label = ' Numerical results for m = 3', marker = 'o')




plt.xlabel('h', fontsize = 12)
plt.ylabel(r'$e_N$', fontsize = 12)
# plt.title('Error Graph of Example 2', fontsize = 14)
plt.grid(True)
plt.legend(fontsize = 10)
plt.tight_layout()



plt.show()

























#%%

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import quad, dblquad, tplquad
import math
import sympy as sp
from sympy import symbols, simplify, Poly
from tabulate import tabulate
from prettytable import PrettyTable

NN=[2**(j) for j in range(2,9)]

sci_Nota_Max_of_Errors_1=[2.56e-2, 6.17e-3, 1.47e-3, 3.54e-4, 8.59e-5, 2.10e-5, 5.18e-6]
sci_Nota_Max_of_Errors_2= [6.07e-3, 6.76e-4, 7.53e-5, 8.38e-6, 9.34e-7, 1.03e-7, 1.14e-8]


Ratio_of_Max_Error_1=[]
for i in range(len(sci_Nota_Max_of_Errors_1)-1):
    # Result_of_ratios = round(math.log(Max_of_Error[i]/Max_of_Error[i+1], 2),3)
    result_of_ratio_of_Error_1 = round(sci_Nota_Max_of_Errors_1[i]/sci_Nota_Max_of_Errors_1[i+1],2)
    Ratio_of_Max_Error_1.append(result_of_ratio_of_Error_1)
    
Ratio_of_Max_Error_2=[]
for i in range(len(sci_Nota_Max_of_Errors_2)-1):
    # Result_of_ratios = round(math.log(Max_of_Error[i]/Max_of_Error[i+1], 2),3)
    result_of_ratio_of_Error_2 = round(sci_Nota_Max_of_Errors_2[i]/sci_Nota_Max_of_Errors_2[i+1],2)
    Ratio_of_Max_Error_2.append(result_of_ratio_of_Error_2)

    
# sci_Nota_Max_of_Errors=[f'{i : .10e}' for i in Max_of_Error]
    
    
table=PrettyTable()
table.field_names=['N', 'Max_of_Errors_1', 'Ratio_of_Max_Errors_1', 'Max_of_Errors_2', 'Ratio_of_Max_Errors_2']


max_lenth=max(len(NN), len(sci_Nota_Max_of_Errors_1), len(Ratio_of_Max_Error_1), len(sci_Nota_Max_of_Errors_2), len(Ratio_of_Max_Error_2))
Ratio_of_Max_Error_1.insert(0, '-')
Ratio_of_Max_Error_2.insert(0, '-')
# Ratio_of_Max_Error_2 = [None]  + Ratio_of_Max_Error_2

for i in range(max_lenth):
    table.add_row([NN[i], sci_Nota_Max_of_Errors_1[i], Ratio_of_Max_Error_1[i], sci_Nota_Max_of_Errors_2[i], Ratio_of_Max_Error_2[i] ])
    
latex_table = table.get_latex_string()
print(latex_table)

print(table)



end = time.perf_counter()


elapsed_hours = (end-start)/3600

print(f'Execution time: {elapsed_hours: 6f}')




#%%

# Numerical Results for m = 2

# \begin{tabular}{ccc}
# N & Max_of_Error & Ratio_of_Max_Errors \\
# 4 &  2.5604993823e-02 & - \\
# 8 &  6.1705582101e-03 & 4.15 \\
# 16 &  1.4740886096e-03 & 4.19 \\
# 32 &  3.5437753199e-04 & 4.16 \\
# 64 &  8.5977001443e-05 & 4.12 \\
# 128 &  2.1031782252e-05 & 4.09 \\
# 256 &  5.1781062348e-06 & 4.06 \\
# \end{tabular}

#%%

# Numerical Results for m = 3

# \begin{tabular}{ccc}
# N & Max_of_Error & Ratio_of_Max_Errors \\
# 4 &  6.0706310100e-03 & - \\
# 8 &  6.7603967312e-04 & 8.98 \\
# 16 &  7.5285359774e-05 & 8.98 \\
# 32 &  8.3839538147e-06 & 8.98 \\
# 64 &  9.3365671331e-07 & 8.98 \\
# 128 &  1.0351684392e-07 & 9.02 \\
# 256 &  1.1409531850e-08 & 9.07 \\
# \end{tabular}




















