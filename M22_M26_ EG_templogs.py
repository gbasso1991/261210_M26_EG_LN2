#%% Librerias y paquetes 
import numpy as np
from uncertainties import ufloat, unumpy
import matplotlib.pyplot as plt
import pandas as pd
from glob import glob
import os
import chardet
import re
from datetime import datetime
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
pendiente_HvsI = 3716.3 # 1/m
ordenada_HvsI = 1297.0 # A/m
import warnings
# from clase_resultados import ResultadosESAR
#%% Lector Templog

def lector_templog(path, sincronizo_CH1_t=10, delta_T_min=0.8):
    '''
    15 Oct 26
    Busca archivo *templog.csv en directorio especificado.
    Si sincronizo_CH1_t no es None, sincroniza la curva para que el punto
    anterior al primer cambio de CH1 >= delta_T_min quede en t=sincronizo_CH1_t.
    Recorta CH1 y CH2 con los mismos índices.
    Retorna timestamp, time, temp_CH1, temp_CH2.
    '''
    data = pd.read_csv(path,sep=';',header=5,
                       names=('Timestamp','T_CH1','T_CH2'),usecols=(0,1,2),
                       decimal=',',engine='python')
    temp_CH1 = pd.Series(data['T_CH1']).to_numpy(dtype=float)
    temp_CH2 = pd.Series(data['T_CH2']).to_numpy(dtype=float)
    timestamp = np.array([datetime.strptime(date,'%Y/%m/%d %H:%M:%S') for date in data['Timestamp']])
    time = np.array([(t-timestamp[0]).total_seconds() for t in timestamp])

    if sincronizo_CH1_t is not None:
        indx_cambios = np.where(np.abs(np.diff(temp_CH1)) >= delta_T_min)[0]

        if len(indx_cambios) == 0:
            warnings.warn(f'{os.path.basename(path)}: CH1 no presenta cambios >= {delta_T_min:.1f} °C. No se sincroniza.')
        else:
            indx_anterior = indx_cambios[0]
            t_anterior = time[indx_anterior]

            if np.isclose(t_anterior, sincronizo_CH1_t):
                warnings.warn(f'{os.path.basename(path)}: el punto anterior al primer cambio ya está en t={sincronizo_CH1_t:.1f} s. No hace falta recortar.')
            elif t_anterior < sincronizo_CH1_t:
                warnings.warn(f'{os.path.basename(path)}: el primer cambio ocurre demasiado pronto; el punto anterior está en t={t_anterior:.1f} s, antes de los {sincronizo_CH1_t:.1f} s solicitados. No se sincroniza mediante recorte.')
            else:
                tiempo_a_recortar = t_anterior - sincronizo_CH1_t
                indx_inicio = np.searchsorted(time, tiempo_a_recortar, side='left')
                segundos_recortados = time[indx_inicio]
                timestamp = timestamp[indx_inicio:]
                time = time[indx_inicio:] - tiempo_a_recortar
                temp_CH1 = temp_CH1[indx_inicio:]
                temp_CH2 = temp_CH2[indx_inicio:]
                print(f'{os.path.basename(path)}: recortados {segundos_recortados:.1f} s del comienzo; punto anterior al cambio en t={time[indx_anterior-indx_inicio]:.1f} s.')

    return timestamp, time, temp_CH1, temp_CH2

#%% Curvatura
def curvatura(T):
    ancho_de_ventana=11
    dT=savgol_filter(T,window_length=ancho_de_ventana,polyorder=3,deriv=1,delta=1.0)
    dTT=savgol_filter(T,window_length=ancho_de_ventana,polyorder=3,deriv=2,delta=1.0)
    curv=np.abs(dTT)/(1+dT**2)**1.5
    return dT,dTT,curv
def expo(t,A,B,tau):
    return A + B*np.exp(-t/tau)
def biexpo(t,A,B1,tau1,B2,tau2):
    return A + B1*np.exp(-t/tau1) + B2*np.exp(-t/tau2)
#%%
def separa_enfriamiento_calentamiento(t,T_C,T_B,delta_T_salto=1,tiempo_previo=10):
    # Enfriamiento: desde el inicio hasta el mínimo de cada canal
    i_min_C = np.argmin(T_C)
    i_min_B = np.argmin(T_B)
    t_enf_C = t[:i_min_C+1] - t[0]
    T_enf_C = T_C[:i_min_C+1]
    t_enf_B = t[:i_min_B+1] - t[0]
    T_enf_B = T_B[:i_min_B+1]

    # Calentamiento: detectar el primer salto positivo de CH1 posterior al mínimo
    candidatos = np.where((np.diff(T_C) >= delta_T_salto) & (np.arange(len(T_C)-1) >= i_min_C))[0]
    if len(candidatos) == 0:
        warnings.warn('No se encontró un salto positivo en CH1 de al menos '
                      f'{delta_T_salto:.1f} °C después del mínimo. Se omite el calentamiento.')
        t_cal_C = T_cal_C = t_cal_B = T_cal_B = None
    else:
        i_salto = candidatos[0]
        t_salto = t[i_salto]
        i_inicio = np.searchsorted(t, t_salto-tiempo_previo, side='left')
        t_cal_C = t[i_inicio:] - t_salto
        T_cal_C = T_C[i_inicio:]
        t_cal_B = t[i_inicio:] - t_salto
        T_cal_B = T_B[i_inicio:]
        print(f'Salto CH1: ΔT = {T_C[i_salto+1]-T_C[i_salto]:.2f} °C; '
              f't salto = {t_salto:.1f} s; '
              f'inicio del calentamiento = {t[i_inicio]:.1f} s; '
              f'tiempo previo conservado = {t_salto-t[i_inicio]:.1f} s\n')

    return (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),(t_cal_C,T_cal_C),(t_cal_B,T_cal_B)

#%% Imports Experimento 1

temps_M26_exp1 = glob("exp1/*.csv",recursive=True) 
temps_M22_exp2 = glob("exp2/**/*.csv",recursive=True) 

for t in [temps_M26_exp1,temps_M22_exp2]:
    t.sort()
    for tt in t:
        print('  -',os.path.basename(tt))
    print('-'*50)
        
print('\nInformacion importante: ')
print('  CH1: Centro del criovial (temp_C)\n  CH2: Borde del criovial (temp_B)\n') 

campos = {'150dA':(15.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '140dA':(14.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '130dA':(13.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '120dA':(12.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '110dA':(11.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '100dA':(10.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '090dA':(9.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '080dA':(8.0*pendiente_HvsI+ordenada_HvsI)/1000,
          '070dA':(7.5*pendiente_HvsI+ordenada_HvsI)/1000,
          '000dA':0.0}


#%% ploteo individual exp1
colors = ['C0','C1','C2','C3','C4','C5','C6']

for i,p in enumerate(temps_M26_exp1[:]):
    _,time,temp_C, temp_B = lector_templog(p,sincronizo_CH1_t=None,delta_T_min=0.8)

    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]

    fig,ax = plt.subplots(1,1,figsize=(10,5),sharex=True,constrained_layout=True)

    ax.plot(time,temp_C,'-',c=colors[i],label=f'{campos["150dA"]:.1f} kA/m  - Centro') 
    ax.plot(time,temp_B,'-.',c=colors[i],label=f'{campos["150dA"]:.1f} kA/m  - Borde')
    ax.vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],color=colors[i],ls='--',
           label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')

    ax.axvline(10,color='grey',ls='--',lw=1)
    ax.set_title(f'{os.path.basename(p)[14:-4]}',loc='left')
    ax.set_xlabel('Tiempo [s]')
    ax.grid()
    ax.legend(loc='best',shadow=True,frameon=True,ncol=1)
    ax.set_xlim(0,max(time))
    plt.savefig(f'exp1/{os.path.basename(p)[14:-4]}.png',dpi=300)


#%% Enfriamiento Centro y Borde Exp 1

fig_enf_M26,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')

for i,p in enumerate(temps_M26_exp1):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=None)
    (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),_,_ = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    
    ax.plot(t_enf_C,T_enf_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_enf_B,T_enf_B,'-',label=f'{os.path.basename(p)[14:-4]}')

for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')

bx.set_xlabel('t (s)')
bx.set_xlim(0,)
plt.suptitle('M26 - EG51% + FF49%\nEnfriamiento LN$_2$')

#%%  Calentamiento Centro y Borde Exp1
fig_cal_M26,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
for i,p in enumerate(temps_M26_exp1):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=None)
    _,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    if t_cal_C is None:
        continue
    ax.plot(t_cal_C,T_cal_C,'.-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_cal_B,T_cal_B,'.-',label=f'{os.path.basename(p)[14:-4]}')
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')
bx.set_xlabel('t (s)')
bx.set_xlim(0,)
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')
bx.set_xlim(-5,45)
# bx.set_ylim(-200,-140)
plt.suptitle('M26 - EG51% + FF49%\nCalentamiento RF')

#%% Ajustes lineales de calentamiento
def lineal(x,m,n):
    return m*x+n


def ajuste_calentamiento(time, T, T_min_fit=-60, T_max_fit=0):

    # Índice de temperatura mínima
    indx_min = np.argmin(T)

    # Recorte desde el mínimo en adelante
    t = time[indx_min:]
    temp = T[indx_min:]

    # Primer ajuste: desde el mínimo hasta -100 °C
    mask1 = temp <= -100
    t1, T1 = t[mask1], temp[mask1]

    # Segundo ajuste: intervalo definido por argumentos
    mask2 = (temp >= T_min_fit) & (temp <= T_max_fit)
    t2, T2 = t[mask2], temp[mask2]

    # Ajustes lineales
    popt1 = np.polyfit(t1, T1, 1)
    popt2 = np.polyfit(t2, T2, 1)

    # Rectas evaluadas en los mismos tiempos de los datos
    ajuste1 = np.polyval(popt1, t1)
    ajuste2 = np.polyval(popt2, t2)

    # Tasas de calentamiento en °C/min
    tasa1 = popt1[0]*60
    tasa2 = popt2[0]*60

    return (t, temp,
            t1, ajuste1, tasa1,
            t2, ajuste2, tasa2)
#%%
p = temps_M26_exp1[0]

_,time,temp_C,temp_B = lector_templog(p, sincronizo_CH1_t=None)

# Centro
resultado_C = ajuste_calentamiento(time, temp_C,T_min_fit=-60,T_max_fit=0)

# # Borde
# resultado_B = ajuste_calentamiento(time, temp_B,T_min_fit=-60,T_max_fit=0)


fig,ax = plt.subplots(figsize=(10,5),constrained_layout=True)

t,TC,t1,ajuste1,tasa1,t2,ajuste2,tasa2 = resultado_C

ax.plot(t,TC,'-',c='C0',label='Centro')

# Primer ajuste
ax.plot(t1,TC[np.isin(t,t1)],'.',c='tab:red',ms=4)
ax.plot(t1,ajuste1,'--',c='tab:red',lw=2,label=f'{tasa1:.2f} °C/min (1)')

# # Segundo ajuste
# ax.plot(t2,TC[np.isin(t,t2)],'.',c='tab:green',ms=4)
# ax.plot(t2,ajuste2,'--',c='tab:green',lw=2,
#         label=f'{tasa2:.2f} °C/min (2)')

ax.set_xlabel('Tiempo [s]')
ax.set_ylabel('Temperatura [°C]')
ax.grid()
ax.legend()
plt.show()

#%% Ploteo individual exp1 - Calentamiento

colors = ['C0','C1','C2','C3','C4','C5','C6']

# Límites de temperatura para el ajuste lineal
T_min_fit = -100
T_max_fit = -50

for i,p in enumerate(temps_M26_exp1):

    _,time,temp_C,temp_B = lector_templog(
        p, sincronizo_CH1_t=None, delta_T_min=0.8    )

    # Ajustes independientes para centro y borde
    t_C, TC, t_fit_C, T_fit_C, popt_C = ajuste_calentamiento(
        time, temp_C, T_min_fit, T_max_fit
    )

    t_B, TB, t_fit_B, T_fit_B, popt_B = ajuste_calentamiento(
        time, temp_B, T_min_fit, T_max_fit
    )

    fig,ax = plt.subplots(figsize=(10,5),constrained_layout=True)

    # Curvas de calentamiento
    ax.plot(t_C,TC,'-',c=colors[i],
            label='Centro')

    ax.plot(t_B,TB,'-.',c=colors[i],
            label='Borde')

    # Ajuste lineal
    if popt_C is not None:

        pendiente_C, ordenada_C = popt_C

        ax.plot(t_fit_C,T_fit_C,'--',c='red',lw=2,
                label=f'Ajuste centro: {pendiente_C*60:.2f} °C/min')

    if popt_B is not None:

        pendiente_B, ordenada_B = popt_B

        ax.plot(t_fit_B,T_fit_B,'--',c='black',lw=2,
                label=f'Ajuste borde: {pendiente_B*60:.2f} °C/min')

    # Límites de temperatura utilizados
    ax.axhline(T_min_fit,color='grey',ls=':',lw=1)
    ax.axhline(T_max_fit,color='grey',ls=':',lw=1)

    ax.set_title(f'{os.path.basename(p)[14:-4]}',loc='left')
    ax.set_xlabel('Tiempo [s]')
    ax.set_ylabel('Temperatura [°C]')

    ax.grid()
    ax.legend(loc='best',shadow=True,frameon=True)
    #ax.set_xlim(0,)

    # plt.savefig(
    #     f'exp1/{os.path.basename(p)[14:-4]}_calentamiento.png',
    #     dpi=300
    # )

    plt.show()




#%% Exp2 ploteo individual 
##############################################################
colors = ['C0','C1','C2','C3','C4','C5','C6']

p = temps_M22_exp2[0]
i=0
_,time,temp_C, temp_B = lector_templog(p,sincronizo_CH1_t=None,delta_T_min=0.8)

delta_CB = temp_C - temp_B
indx_max_DT = np.argmax(delta_CB) 
t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]


_,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
mask1 = (t_cal_C >=0) & (t_cal_C < 10)
mask2 = (t_cal_C >= 20) & (t_cal_C <90)
popt1,pcov1=curve_fit(f=lineal, xdata=t_cal_C[mask1], ydata=T_cal_C[mask1])
popt2,pcov2=curve_fit(f=lineal, xdata=t_cal_C[mask2], ydata=T_cal_C[mask2])

fig,(ax,bx) = plt.subplots(2,1,figsize=(10,8),sharex=False,constrained_layout=True)

ax.plot(time,temp_C,'-',c=colors[i],label='Centro') 
ax.plot(time,temp_B,'-.',c=colors[i],label='Borde')
ax.vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],color=colors[i],ls='--',
        label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')

ax.axvline(10,color='grey',ls='--',lw=1)
ax.set_title(f'{os.path.basename(p)[14:-4]}',loc='left')
bx.set_title('Calentamiento',loc='left')
bx.plot(t_cal_C,T_cal_C,'-',c=colors[i],label='Centro')
bx.plot(t_cal_B,T_cal_B,'-.',c=colors[i],label='Borde')

bx.plot(t_cal_C[mask1], lineal(t_cal_C[mask1], *popt1), '--', c='orange', lw=2,
label=f'AL Centro: {popt1[0]*60:.1f} °C/min')
bx.plot(t_cal_C[mask2], lineal(t_cal_C[mask2], *popt2), '--', c='red', lw=2,
label=f'AL Centro: {popt2[0]*60:.1f} °C/min')

bx.set_xlabel('Tiempo [s]')
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    a.set_xlim(0,)
plt.savefig(f'exp1/{os.path.basename(p)[14:-4]}_ajuste_calentamiento.png',dpi=300)


#%%

p = temps_M22_exp2[3]
i=1
_,time,temp_C, temp_B = lector_templog(p,sincronizo_CH1_t=None,delta_T_min=0.8)

delta_CB = temp_C - temp_B
indx_max_DT = np.argmax(delta_CB) 
t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]


_,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
mask1 = (t_cal_C >=0) & (t_cal_C < 35)
mask2 = (t_cal_C >= 50) & (t_cal_C <245)
popt1,pcov1=curve_fit(f=lineal, xdata=t_cal_C[mask1], ydata=T_cal_C[mask1])
popt2,pcov2=curve_fit(f=lineal, xdata=t_cal_C[mask2], ydata=T_cal_C[mask2])

fig,(ax,bx) = plt.subplots(2,1,figsize=(10,8),sharex=False,constrained_layout=True)

ax.plot(time,temp_C,'-',c=colors[i],label='Centro') 
ax.plot(time,temp_B,'-.',c=colors[i],label='Borde')
ax.vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],color=colors[i],ls='--',
        label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')

ax.axvline(10,color='grey',ls='--',lw=1)
ax.set_title(f'{os.path.basename(p)[14:-4]}',loc='left')
bx.set_title('Calentamiento',loc='left')
bx.plot(t_cal_C,T_cal_C,'-',c=colors[i],label='Centro')
bx.plot(t_cal_B,T_cal_B,'-.',c=colors[i],alpha=0.3,label='Borde')

bx.plot(t_cal_C[mask1], lineal(t_cal_C[mask1], *popt1), '--', c='green', lw=2,
label=f'AL Centro: {popt1[0]*60:.1f} °C/min')
bx.plot(t_cal_C[mask2], lineal(t_cal_C[mask2], *popt2), '--', c='green', lw=2,
label=f'AL Centro: {popt2[0]*60:.1f} °C/min')

bx.set_xlabel('Tiempo [s]')
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    a.set_xlim(0,)
plt.savefig(f'exp1/{os.path.basename(p)[14:-4]}_ajuste_calentamiento.png',dpi=300)





#%% Enfriamiento Centro y Borde Exp 2
fig_enf_M22,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')

for i,p in enumerate(temps_M22_exp2[:3]):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=None)
    (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),_,_ = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    
    ax.plot(t_enf_C,T_enf_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_enf_B,T_enf_B,'-',label=f'{os.path.basename(p)[14:-4]}')

for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    a.set_ylabel('T (°C)')

bx.set_xlabel('t (s)')
bx.set_xlim(0,)
plt.suptitle('M22 - EG51% + FF49%\nEnfriamiento LN$_2$')
#%%
fig_cal_M22,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
for i,p in enumerate(temps_M22_exp2[:3]):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=None)
    _,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    if t_cal_C is None:
        continue
    ax.plot(t_cal_C,T_cal_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_cal_B,T_cal_B,'-',label=f'{os.path.basename(p)[14:-4]}')
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')
bx.set_xlabel('t (s)')
bx.set_xlim(0,)
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    a.set_ylabel('T (°C)')
bx.set_xlim(-5,)
# bx.set_ylim(-200,-140)
plt.suptitle('M22 - EG51% + FF49%\nCalentamiento RF')



#%%


colors = ['C0','C1','C2','C3','C4','C5','C6']

fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True, constrained_layout=True)

for i,p in enumerate(temps_M22_exp2):
    _,time,temp_C, temp_B = lector_templog(p,sincronizo_CH1_t=None,delta_T_min=0.8)

    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]

    if 'C10' in p:
        print(p)
        axs[0].plot(time,temp_C,'-',label='Centro') 
        axs[0].plot(time,temp_B,'-.',label='Borde')
        # axs[0].vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],ls='--',
        #     label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')

    elif 'C08' in p:
        print(p)
        axs[1].plot(time,temp_C,'-',label='Centro') 
        axs[1].plot(time,temp_B,'-.',label='Borde')
        # axs[1].vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],ls='--',
        #     label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')
        
    elif 'C06' in p:
            print(p)
            axs[2].plot(time,temp_C,'-',label='Centro') 
            axs[2].plot(time,temp_B,'-.',label='Borde')
            # axs[2].vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],ls='--',
            #     label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')
            
    elif 'C04' in p:
            print(p)
            axs[3].plot(time,temp_C,'-',label='Centro') 
            axs[3].plot(time,temp_B,'-.',label='Borde')
            # axs[3].vlines(t_max_delta,temp_B[indx_max_DT],temp_C[indx_max_DT],ls='--',
            #     label='ΔT$_{max}$ = '+f'{delta_CB[indx_max_DT]:.1f} °C'+f'\n        t = {t_max_delta:.1f} s')
            
for a in axs:
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    a.set_ylabel('T (°C)')
    a.set_xlim(0,)









#%% M21 comparo por volumen
titulo_1 = 'M21 Comparativa por volumen\nEG51% + FF49% --> LN2 --> 300 kHz & 38 / 29 kA/m '
fig1,(ax1,ax2,ax3) = plt.subplots(3,1,figsize=(10,12),sharex=True,constrained_layout=True)
ax1.set_title('1 mL',loc='left')
ax2.set_title('2 mL',loc='left')
ax3.set_title('5 mL',loc='left')
 
for p in temps_M21:
    _,time,temp_C, temp_B = lector_templog(p)
    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]
    if '1mL' in p and '100dA' in p:
        ax1.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax1.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '1mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax1.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')
    elif '2mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax2.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '2mL' in p and '075dA' in p:
        ax2.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax2.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')
    elif '5mL' in p and '100dA' in p:
        ax3.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '5mL' in p and '075dA' in p:
        ax3.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')    
    elif '5mL' in p and '000dA' in p:
        ax3.plot(time,temp_C,'C2-',label=f'{campos["000dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C2-.',label=f'{campos["000dA"]:.1f} kA/m  - Borde')
for a in (ax1,ax2,ax3):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    #a.axvline(10,color='grey',ls='--',lw=1)
    a.set_ylabel('T (°C)')
ax3.set_xlabel('t (s)')
ax3.set_xlim(0,700)
plt.suptitle(titulo_1)

#%% M22 Comparo por volumen
titulo_2 = 'M22 Comparativa por volumen\nEG51% + FF49% --> LN2 --> 300 kHz & 38 / 29 kA/m '

fig2,(ax1,ax2,ax3) = plt.subplots(3,1,figsize=(10,12),sharex=True,constrained_layout=True)
ax1.set_title('1 mL',loc='left')
ax2.set_title('2 mL',loc='left')
ax3.set_title('5 mL',loc='left')
 
for p in temps_M22:
    _,time,temp_C, temp_B = lector_templog(p)
    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]
    if '2mL' in p and '100dA' in p:
        ax1.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax1.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '2mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax1.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')
    elif '3mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax2.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '3mL' in p and '075dA' in p:
        ax2.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax2.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')
    elif '5mL' in p and '100dA' in p:
        ax3.plot(time,temp_C,'C0-',label=f'{campos["100dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C0-.',label=f'{campos["100dA"]:.1f} kA/m  - Borde')
    elif '5mL' in p and '075dA' in p:
        ax3.plot(time,temp_C,'C1-',label=f'{campos["075dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C1-.',label=f'{campos["075dA"]:.1f} kA/m  - Borde')    
    elif '5mL' in p and '000dA' in p:
        ax3.plot(time,temp_C,'C2-',label=f'{campos["000dA"]:.1f} kA/m  - Centro') 
        ax3.plot(time,temp_B,'C2-.',label=f'{campos["000dA"]:.1f} kA/m  - Borde')
for a in (ax1,ax2,ax3):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    #a.axvline(10,color='grey',ls='--',lw=1)
    a.set_ylabel('T (°C)')
ax3.set_xlim(0,600)
ax3.set_xlabel('t (s)')
plt.suptitle(titulo_2)

#%% M21 Comparo por campo
titulo_3 = 'M21 Comparativa por campo\nEG51% + FF49% --> LN2 --> 300 kHz & 38 / 29 kA/m '

fig3,(ax1,ax2) = plt.subplots(2,1,figsize=(10,8),sharex=True,constrained_layout=True)
ax1.set_title('29.2 kA/m',loc='left')
ax2.set_title('38.5 kA/m',loc='left')
 
for p in temps_M21:
    _,time,temp_C, temp_B = lector_templog(p)
    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]
    if '1mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C0-',label=f'1 mL - Centro') 
        ax1.plot(time,temp_B,'C0-.',label=f'1 mL - Borde')
    
    elif '2mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C1-',label=f'2 mL - Centro') 
        ax1.plot(time,temp_B,'C1-.',label=f'2 mL - Borde')
    
    elif '5mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C2-',label=f'5 mL - Centro') 
        ax1.plot(time,temp_B,'C2-.',label=f'5 mL - Borde')
    
    elif '1mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C0-',label=f'1 mL - Centro') 
        ax2.plot(time,temp_B,'C0-.',label=f'1 mL - Borde')
    
    elif '2mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C1-',label=f'2 mL - Centro') 
        ax2.plot(time,temp_B,'C1-.',label=f'2 mL - Borde')
    
    elif '5mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C2-',label=f'5 mL - Centro') 
        ax2.plot(time,temp_B,'C2-.',label=f'5 mL - Borde')
    

for a in (ax1,ax2):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    #a.axvline(10,color='grey',ls='--',lw=1)
    a.set_ylabel('T (°C)')
ax2.set_xlabel('t (s)')
ax2.set_xlim(0,700)
plt.suptitle(titulo_3)

#%% M22 Comparo por campo
titulo_4 = 'M22 Comparativa por campo\nEG51% + FF49% --> LN2 --> 300 kHz & 38 / 29 kA/m '

fig4,(ax1,ax2) = plt.subplots(2,1,figsize=(10,8),sharex=True,constrained_layout=True)
ax1.set_title('29.2 kA/m',loc='left')
ax2.set_title('38.5 kA/m',loc='left')
 
for p in temps_M22:
    _,time,temp_C, temp_B = lector_templog(p)
    delta_CB = temp_C - temp_B
    indx_max_DT = np.argmax(delta_CB) 
    t_max_delta , T_max_delta = time[indx_max_DT] , temp_C[indx_max_DT]
    if '2mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C0-',label=f'2 mL - Centro') 
        ax1.plot(time,temp_B,'C0-.',label=f'2 mL - Borde')
    
    elif '3mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C1-',label=f'3 mL - Centro') 
        ax1.plot(time,temp_B,'C1-.',label=f'3 mL - Borde')
    
    elif '5mL' in p and '075dA' in p:
        ax1.plot(time,temp_C,'C2-',label=f'5 mL - Centro') 
        ax1.plot(time,temp_B,'C2-.',label=f'5 mL - Borde')
    
    elif '2mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C0-',label=f'2 mL - Centro') 
        ax2.plot(time,temp_B,'C0-.',label=f'2 mL - Borde')
    
    elif '3mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C1-',label=f'3 mL - Centro') 
        ax2.plot(time,temp_B,'C1-.',label=f'3 mL - Borde')
    
    elif '5mL' in p and '100dA' in p:
        ax2.plot(time,temp_C,'C2-',label=f'5 mL - Centro') 
        ax2.plot(time,temp_B,'C2-.',label=f'5 mL - Borde')
    

for a in (ax1,ax2):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=1)
    #a.axvline(10,color='grey',ls='--',lw=1)
    a.set_ylabel('T (°C)')
ax2.set_xlabel('t (s)')
ax2.set_xlim(0,600)
plt.suptitle(titulo_4)

#%% salvo figuras 
fig1.savefig('resultados/M21_comparativa_Vol.png',dpi=300)
fig2.savefig('resultados/M22_comparativa_Vol.png',dpi=300)
fig3.savefig('resultados/M21_comparativa_campo.png',dpi=300)
fig4.savefig('resultados/M22_comparativa_campo.png',dpi=300)


#%% Comparo enfriamiento/calentamiento para cada campo
import warnings

# labels = [f'{H0[i]:.1f}' for i in range(len(H0))]
# paths_300kHz = [temps_150[0],temps_125[0],temps_100[0],temps_090[0],temps_085[0],temps_080[0],temps_075[0],temps_060[0]]

def separa_enfriamiento_calentamiento(t,T_C,T_B,delta_T_salto=0.8,tiempo_previo=5):
    # Enfriamiento: desde el inicio hasta el mínimo de cada canal
    i_min_C = np.argmin(T_C)
    i_min_B = np.argmin(T_B)
    t_enf_C = t[:i_min_C+1] - t[0]
    T_enf_C = T_C[:i_min_C+1]
    t_enf_B = t[:i_min_B+1] - t[0]
    T_enf_B = T_B[:i_min_B+1]

    # Calentamiento: detectar el primer salto positivo de CH1 posterior al mínimo
    candidatos = np.where((np.diff(T_C) >= delta_T_salto) & (np.arange(len(T_C)-1) >= i_min_C))[0]
    if len(candidatos) == 0:
        warnings.warn('No se encontró un salto positivo en CH1 de al menos '
                      f'{delta_T_salto:.1f} °C después del mínimo. Se omite el calentamiento.')
        t_cal_C = T_cal_C = t_cal_B = T_cal_B = None
    else:
        i_salto = candidatos[0]
        t_salto = t[i_salto]
        i_inicio = np.searchsorted(t, t_salto-tiempo_previo, side='left')
        t_cal_C = t[i_inicio:] - t_salto
        T_cal_C = T_C[i_inicio:]
        t_cal_B = t[i_inicio:] - t_salto
        T_cal_B = T_B[i_inicio:]
        print(f'Salto CH1: ΔT = {T_C[i_salto+1]-T_C[i_salto]:.2f} °C; '
              f't salto = {t_salto:.1f} s; '
              f'inicio del calentamiento = {t[i_inicio]:.1f} s; '
              f'tiempo previo conservado = {t_salto-t[i_inicio]:.1f} s\n')

    return (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),(t_cal_C,T_cal_C),(t_cal_B,T_cal_B)

#%% M21 Enfriamiento Centro y Borde

fig_enf_M21,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')

for i,p in enumerate(temps_M21):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=10)
    (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),_,_ = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    
    ax.plot(t_enf_C,T_enf_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_enf_B,T_enf_B,'-',label=f'{os.path.basename(p)[14:-4]}')

for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')

bx.set_xlabel('t (s)')
bx.set_xlim(0,)
plt.suptitle('M21 - EG51% + FF49%\nEnfriamiento LN$_2$')

#%% M21 Calentamiento Centro y Borde
fig_cal_M21,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
for i,p in enumerate(temps_M21):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=10)
    _,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    if t_cal_C is None:
        continue
    ax.plot(t_cal_C,T_cal_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_cal_B,T_cal_B,'-',label=f'{os.path.basename(p)[14:-4]}')
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')
bx.set_xlabel('t (s)')
bx.set_xlim(0,)
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')
bx.set_xlim(-5,)
# bx.set_ylim(-200,-140)
plt.suptitle('M21 - EG51% + FF49%\nCalentamiento RF')


#%%
#%% M22 Enfriamiento Centro y Borde
fig_enf_M22,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')

for i,p in enumerate(temps_M22):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=10)
    (t_enf_C,T_enf_C),(t_enf_B,T_enf_B),_,_ = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    
    ax.plot(t_enf_C,T_enf_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_enf_B,T_enf_B,'-',label=f'{os.path.basename(p)[14:-4]}')

for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')

bx.set_xlabel('t (s)')
bx.set_xlim(0,250)
plt.suptitle('M22 - EG51% + FF49%\nEnfriamiento LN$_2$')

#%% M22 Calentamiento Centro y Borde
fig_cal_M22,(ax,bx) = plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
for i,p in enumerate(temps_M22):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=10)
    _,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    if t_cal_C is None:
        continue
    ax.plot(t_cal_C,T_cal_C,'-',label=f'{os.path.basename(p)[14:-4]}')
    bx.plot(t_cal_B,T_cal_B,'-',label=f'{os.path.basename(p)[14:-4]}')
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')
bx.set_xlabel('t (s)')
bx.set_xlim(0,)
for a in (ax,bx):
    a.grid()
    a.legend(loc='best',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')
bx.set_xlim(-5,400)
# bx.set_ylim(-200,-140)
plt.suptitle('M22 - EG51% + FF49%\nCalentamiento RF')
#%% salvo figuras
fig_enf_M21.savefig('resultados/M21_EG51_FF49_LN2_Enfriamiento',dpi=300)
fig_cal_M21.savefig('resultados/M21_EG51_FF49_LN2_Calentamiento',dpi=300)
fig_enf_M22.savefig('resultados/M22_EG51_FF49_LN2_Enfriamiento',dpi=300)
fig_cal_M22.savefig('resultados/M22_EG51_FF49_LN2_Calentamiento',dpi=300)





#%% Calentamiento Centro y Borde sin Transicion de Fase
fig_cal_sin_TF, (ax,bx,cx) = plt.subplots(3,1,figsize=(10,9),sharex=True,constrained_layout=True)
ax.set_title('Centro (CH1)',loc='left')
bx.set_title('Borde (CH2)',loc='left')
cx.set_title('Diferencia de Temperatura',loc='left')

ainset=ax.inset_axes([0.5,0.11,0.48,0.43])
ainset.grid()
for i,p in enumerate(paths_300kHz[:4]):
    _,time,temp_C,temp_B = lector_templog(p,sincronizo_CH1_t=10)
    _,_,(t_cal_C,T_cal_C),(t_cal_B,T_cal_B) = separa_enfriamiento_calentamiento(time,temp_C,temp_B)
    if t_cal_C is None:
        continue
    ax.plot(t_cal_C,T_cal_C,'-',label=labels[i])
    bx.plot(t_cal_B,T_cal_B,'-',label=labels[i])
    cx.plot(t_cal_C,T_cal_C-T_cal_B,'-',label=labels[i])
    indx_max_T_C = np.argmax(T_cal_C)
    ax.axhspan(ymin=-60,ymax=-40,color='tab:purple',alpha=0.1)
    bx.axhspan(ymin=-60,ymax=-40,color='tab:purple',alpha=0.1)
    ainset.axhspan(ymin=-60,ymax=-40,color='tab:purple',alpha=0.1)
    ainset.plot(t_cal_C,T_cal_C,'-')
    ainset.set_xlim(10,120)
    ainset.set_ylim(-70,-30)
    
    # ax.axvline(t_cal_C[indx_max_T_C],c=C[i],ls='--',lw=0.8)
    # bx.axvline(t_cal_C[indx_max_T_C],c=C[i],ls='--',lw=0.8)
    cx.axvline(t_cal_C[indx_max_T_C],c=C[i],ls='--',lw=0.8)
cx.set_xlabel('t (s)')
cx.set_xlim(-5,140)
for a in (ax,bx,cx):
    a.grid()
    a.legend(loc='upper right',shadow=True,frameon=True,ncol=2)
    a.set_ylabel('T (°C)')
plt.suptitle('M21 - EG51% + FF49%\nCalentamiento RF - Sin TF')

#%%





#%% Curvatura
fig1,(ax,ax2,ax3) = plt.subplots(3,1,figsize=(10,10),constrained_layout=True)
ax.set_title('Temperatura vs tiempo',loc='left')
ax2.set_title('Curvatura vs temperatura: −180 a −100 °C',loc='left')
ax3.set_title('Curvatura vs temperatura: −100 a 0 °C',loc='left')

for i,p in enumerate(paths_300kHz):
    _,time,temp,_ = lector_templog(p)
    indx_min = np.argmin(temp)
    indx_max = indx_min + np.argmax(temp[indx_min:])
    print('\n',os.path.basename(p))
    print(f'Idc = {Idc_values[i]:.1f} A; H0 = {H0[i]:.1f} kA/m')
    print(f'T min = {temp[indx_min]:.1f} °C ({temp[indx_min]+273.15:.1f} K) alcanzada en {time[indx_min]:.1f} s')
    print(f'T max = {temp[indx_max]:.1f} °C ({temp[indx_max]+273.15:.1f} K) alcanzada en {time[indx_max]:.1f} s')

    t_curv = time[indx_min:indx_max+1]
    T_curv = temp[indx_min:indx_max+1]
    mask = T_curv < 10
    T_curv = T_curv[mask]
    t_curv = t_curv[mask]
    _,_,curv = curvatura(T_curv)

    label = f'{H0[i]:.1f}'
    ax.plot(t_curv-t_curv[0],T_curv,'.-',label=label)
    ax2.plot(T_curv,curv,'.-',label=label)
    ax3.plot(T_curv,curv,'.-',label=label)

# Zonas de interés
# ax.axhspan(-150,-75,color='tab:red',alpha=0.2,zorder=-1)
# ax.axhspan(-75,-50,color='tab:purple',alpha=0.2,zorder=-1)
# ax2.axvspan(-150,-75,color='tab:red',alpha=0.2,zorder=-1)
# ax2.axvspan(-75,-50,color='tab:purple',alpha=0.2,zorder=-1)
# ax3.axvspan(-75,-50,color='tab:purple',alpha=0.2,zorder=-1)

# Referencia de curvatura
ax2.axhline(0.02,color='k',ls='--',lw=1,label='Curvatura = 0.02')
ax3.axhline(0.02,color='k',ls='--',lw=1,label='Curvatura = 0.02')

# Límites de los ejes
ax2.set_ylim(0,0.05)
ax3.set_ylim(0,0.05)
ax2.set_xlim(-180,-100)
ax3.set_xlim(-100,0)

# Etiquetas
ax.set_xlabel('t (s)')
ax.set_ylabel('T (°C)')
ax2.set_ylabel('Curvatura')
ax3.set_ylabel('Curvatura')
ax3.set_xlabel('T (°C)')

for a in [ax,ax2,ax3]:
    a.grid()
    a.legend(title='H₀ (kA/m)',ncol=2,shadow=True,frameon=True)

plt.suptitle('EG 51% – FF 49% | LN₂ → RF\nf = 300 kHz | Idc = '+str(Idc_values)+' A')
#%% Ahora los otros campos
fig2,(ax,ax2,ax3) = plt.subplots(3,1,figsize=(10,10),constrained_layout=True)
ax.set_title('Temp vs time',loc='left')
ax2.set_title('Curvatura vs Temp',loc='left')
ax3.set_title('Curvatura vs Temp',loc='left')

for i,p in enumerate(paths_300kHz):
    if (i>2) & (i<6):
        _,time,temp,_ = lector_templog(p)
        indx_min = np.argmin(temp)
        indx_max = indx_min + np.argmax(temp[indx_min:])
        print('\n',os.path.basename(p))
        print(f'T min = {temp[indx_min]:.1f} C ({temp[indx_min]+273.15:.1f} K) alcanzada en {time[indx_min]:.1f} s')
        print(f'T max = {temp[indx_max]:.1f} C ({temp[indx_max]+273.15:.1f} K) alcanzada en {time[indx_max]:.1f} s')

        t_curv = time[indx_min:indx_max]
        T_curv = temp[indx_min:indx_max]
        
        mask = (T_curv < 10) & (T_curv > -170)
        T_curv = T_curv[mask]
        t_curv = t_curv[mask]
        _,_,curv = curvatura(T_curv)

        ax.plot(t_curv-t_curv[0],T_curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')
        ax2.plot(T_curv,curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')
        ax3.plot(T_curv,curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')

ax.axhspan(-160,-075,color='tab:red',alpha=0.2,zorder=-1)
ax.axhspan(-75,-40,color='tab:purple',alpha=0.2,zorder=-1)
ax2.axvspan(-160,-075,color='tab:red',alpha=0.2,zorder=-1)
ax3.axvspan(-75,-40,color='tab:purple',alpha=0.2,zorder=-1)
ax2.axhline(0.02,color='k',ls='--',lw=1,label='0.02')
ax3.axhline(0.02,color='k',ls='--',lw=1,label='0.02')

ax.set_xlim(0,)
ax2.set_ylim(0,0.1)
ax3.set_ylim(0,0.1)
ax2.set_xlim(-170,-100)
ax3.set_xlim(-100,0)
ax.set_xlabel('t (s)')
ax.set_ylabel('T (°C)')
ax2.set_ylabel('Curvatura')
ax3.set_ylabel('Curvatura')
ax3.set_xlabel('T (°C)')

for a in [ax,ax2,ax3]:
    a.grid()
    a.legend(title='H$_0$ (kA/m)',ncol=1,shadow=True,frameon=True)
plt.suptitle('EG 51% FF 49%    LN2 --> RF\nf = 300 kHz   dA = [120, 110, 100]')
plt.savefig('EG51_FF49_LN2_300kHz_Curvatura_2',dpi=300)
#%%
fig3,(ax,ax2,ax3) = plt.subplots(3,1,figsize=(10,10),constrained_layout=True)
ax.set_title('Temp vs time',loc='left')
ax2.set_title('Curvatura vs Temp',loc='left')
ax3.set_title('Curvatura vs Temp',loc='left')

for i,p in enumerate(paths_300kHz):
    if (i>5) & (i<9):
        _,time,temp,_ = lector_templog(p)
        indx_min = np.argmin(temp)
        indx_max = indx_min + np.argmax(temp[indx_min:])
        print('\n',os.path.basename(p))
        print(f'T min = {temp[indx_min]:.1f} C ({temp[indx_min]+273.15:.1f} K) alcanzada en {time[indx_min]:.1f} s')
        print(f'T max = {temp[indx_max]:.1f} C ({temp[indx_max]+273.15:.1f} K) alcanzada en {time[indx_max]:.1f} s')

        t_curv = time[indx_min:indx_max]
        T_curv = temp[indx_min:indx_max]
        
        mask = (T_curv < 10) & (T_curv > -170)
        T_curv = T_curv[mask]
        t_curv = t_curv[mask]
        _,_,curv = curvatura(T_curv)

        ax.plot(t_curv-t_curv[0],T_curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')
        ax2.plot(T_curv,curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')
        ax3.plot(T_curv,curv,'.-',label=f'H$_0$ = {H0[i]:.1f}')

ax.axhspan(-160,-075,color='tab:red',alpha=0.2,zorder=-1)
ax.axhspan(-75,-40,color='tab:purple',alpha=0.2,zorder=-1)
ax2.axvspan(-160,-075,color='tab:red',alpha=0.2,zorder=-1)
ax3.axvspan(-75,-40,color='tab:purple',alpha=0.2,zorder=-1)
ax2.axhline(0.02,color='k',ls='--',lw=1,label='0.02')
ax3.axhline(0.02,color='k',ls='--',lw=1,label='0.02')

ax.set_xlim(0,)
ax2.set_ylim(0,0.1)
ax3.set_ylim(0,0.1)
ax2.set_xlim(-170,-100)
ax3.set_xlim(-100,0)
ax.set_xlabel('t (s)')
ax.set_ylabel('T (°C)')
ax2.set_ylabel('Curvatura')
ax3.set_ylabel('Curvatura')
ax3.set_xlabel('T (°C)')

for a in [ax,ax2,ax3]:
    a.grid()
    a.legend(title='H$_0$ (kA/m)',ncol=1,shadow=True,frameon=True)
plt.suptitle('EG 51% FF 49%    LN2 --> RF\nf = 300 kHz   dA = [090, 080, 060]')
plt.savefig('EG51_FF49_LN2_300kHz_Curvatura_3',dpi=300)


#%% Ajuste exponencial y bi-exponencial
# Taux=[]
# fits_exp=[]
# fits_biexp=[]
# residuos_exp=[]
# residuos_biexp=[]

# for i,(x,y) in enumerate(zip(t,T)):

#     t_aux,T_aux = x[Indx_min[i]:],y[Indx_min[i]:]

#     # Ajuste exponencial simple
#     p0_exp = [T_aux[-1],T_aux[0]-T_aux[-1],200]

#     (A,B,tau),_ = curve_fit(
#         expo,
#         t_aux,
#         T_aux,
#         p0=p0_exp
#     )

#     Tfit_exp = expo(t_aux,A,B,tau)
#     res_exp = T_aux - Tfit_exp

#     # Ajuste bi-exponencial
#     p0_bi = [
#         T_aux[-1],
#         0.7*(T_aux[0]-T_aux[-1]),50,
#         0.3*(T_aux[0]-T_aux[-1]),300
#     ]

#     (A2,B1,tau1,B2,tau2),_ = curve_fit(
#         biexpo,
#         t_aux,
#         T_aux,
#         p0=p0_bi,
#         maxfev=10000
#     )

#     Tfit_bi = biexpo(t_aux,A2,B1,tau1,B2,tau2)
#     res_bi = T_aux - Tfit_bi

#     # -------------------------------------------------------
#     # Métricas
#     # -------------------------------------------------------
#     sigma = 0.1
#     N = len(T_aux)

#     k_exp = 3
#     k_bi  = 5

#     rss_exp = np.sum(res_exp**2)
#     rss_bi  = np.sum(res_bi**2)

#     r2_exp = 1 - rss_exp/np.sum((T_aux-T_aux.mean())**2)
#     r2_bi  = 1 - rss_bi/np.sum((T_aux-T_aux.mean())**2)

#     rmse_exp = np.sqrt(np.mean(res_exp**2))
#     rmse_bi  = np.sqrt(np.mean(res_bi**2))

#     chi2_exp = np.sum((res_exp/sigma)**2)
#     chi2_bi  = np.sum((res_bi/sigma)**2)

#     chi2red_exp = chi2_exp/(N-k_exp)
#     chi2red_bi  = chi2_bi/(N-k_bi)

#     aic_exp = N*np.log(rss_exp/N) + 2*k_exp
#     aic_bi  = N*np.log(rss_bi/N) + 2*k_bi

#     delta_aic = aic_exp - aic_bi

#     print(f'H0 = {H0[i]:.1f} kA/m')
#     print(f'Exp:   tau = {tau:6.1f} s | RMSE = {rmse_exp:6.3f} °C | R² = {r2_exp:7.5f} | χ²ν = {chi2red_exp:8.2f} | AIC = {aic_exp:8.1f}')
#     print(f'BiExp: tau1 = {tau1:6.1f} s | tau2 = {tau2:6.1f} s | RMSE = {rmse_bi:6.3f} °C | R² = {r2_bi:7.5f} | χ²ν = {chi2red_bi:8.2f} | AIC = {aic_bi:8.1f}')
#     print(f'ΔAIC = {delta_aic:.1f}')
#     print('-'*100)

#     Taux.append(T_aux)
#     fits_exp.append(Tfit_exp)
#     fits_biexp.append(Tfit_bi)
#     residuos_exp.append(res_exp)
#     residuos_biexp.append(res_bi)

#     fig,(ax1,ax2)=plt.subplots(2,1,figsize=(8,5),constrained_layout=True)
#     ax1.plot(t_aux-t_aux[0],T_aux,'.',ms=3,label='Datos')

#     ax1.plot(t_aux-t_aux[0],Tfit_exp,'-',lw=2,label='Exp.')

#     ax1.plot(t_aux-t_aux[0],Tfit_bi,'--',lw=2,label='Bi-exp.')

#     texto = (rf'$\chi^2_{{\nu,\mathrm{{exp}}}}={chi2red_exp:.2f}$' '\n'
#         rf'$\chi^2_{{\nu,\mathrm{{bi}}}}={chi2red_bi:.2f}$' '\n'
#         rf'$\Delta AIC={delta_aic:.1f}$')

#     ax1.text(0.8,0.5,texto,transform=ax1.transAxes,ha='left',va='top',bbox=dict(boxstyle='round',facecolor='white',alpha=0.85))

#     ax1.set_title('Temperatura vs tiempo',loc='left')
#     ax1.set_ylabel('T (°C)')
#     ax1.set_xlabel('t (s)')

#     ax2.set_title('Residuos vs temperatura',loc='left')

#     ax2.plot(T_aux,res_exp,'.-',label='Residuo exp.')

#     ax2.plot(T_aux,res_bi,'.-',label='Residuo bi-exp.')

#     ax2.axhline(0,color='k',lw=1)

#     ax2.set_xlim(-175,0)
#     ax2.set_xlabel('T (°C)')
#     ax2.set_ylabel('Residuo (°C)')

#     for a in [ax1,ax2]:
#         a.grid()
#         a.legend()

#     plt.suptitle(f'2.5 - EG 55% FF 45% - LN2 → RF - H$_0$ = {H0[i]:.1f} kA/m')
# #%% Ploteo todos los resuiduos
# fig26,ax = plt.subplots(figsize=(8,4),constrained_layout=True)
# ax.set_title('Residuos vs Temp - EG 55% FF 45%',loc='left')

# for i in range(len(residuos_biexp)):
#     plt.plot(Taux[i], residuos_biexp[i],'.-',label=f'{H0[i]:.1f}')
# ax.axhline(0,color='k',lw=1)
# ax.axvspan(-150,-075,color='tab:red',alpha=0.2,zorder=-1)
# ax.axvspan(-60,-40,color='tab:orange',alpha=0.2,zorder=-1)
# ax.grid()
# ax.legend(title=' H$_0$ (kA/m)',loc='lower right',ncol=1)
# ax.set_xlim(-170,0)
# ax.set_ylim(-10,10)
#%% salvo figuras
# %% Salvo figuras


fig1.savefig('EG51_FF49_curvatura_150_125_075.png',dpi=300)
fig2.savefig('EG51_FF49_curvatura_120_110_100.png',dpi=300)
fig3.savefig('EG51_FF49_curvatura_090_080_060.png',dpi=300)

# %%
