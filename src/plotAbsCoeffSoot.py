import numpy as np 
import matplotlib.pyplot as plt

sigma_overfv_poitou = lambda wavelength: 5.5/(wavelength*1.e-6) # from poitou et al.2009

def sigma_overfv_BH(wavelength):
        wavenumber = 1./(1.e-6*wavelength) #[m-1]
        ns = 1.811  + 0.1263*np.log(wavelength) + 0.027 *np.log(wavelength)**2 + 0.0417*np.log(wavelength)**3
        ks = 0.5821 + 0.1213*np.log(wavelength) + 0.2309*np.log(wavelength)**2 + 0.01  *np.log(wavelength)**3
        #alphanu = 36*np.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 4*np.pi * ns**2 *ks**2)
        alphanu = 36*np.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 2 * ns**2 *ks**2)
        return alphanu * wavenumber


lamb = np.linspace(0.3,40,100)

ax = plt.subplot(111)
ax.plot(lamb,sigma_overfv_poitou(lamb))
ax.plot(lamb,sigma_overfv_BH(lamb))
ax = plt.twinx()
ax.plot(lamb,sigma_overfv_BH(lamb)/sigma_overfv_poitou(lamb),c='k')
plt.show()


'''
!==============================================================================
!ELEMENTAL SUBROUTINE POD(OMEGA,SOOT_VOLUME_FRAC,PATH_LENGTH_CM,X_PARTICLE)
SUBROUTINE POD(OMEGA,SOOT_VOLUME_FRAC,PATH_LENGTH_CM,X_PARTICLE,TEMP)
!==============================================================================
!! POD CALCULATES PARTICLE OPTICAL DEPTH, X_PARTICLE, OF THE VOLUME FRACTION OF
!! SOOT PARTICLES IN GAS CLOUD.  RIN AND RIK ARE
!! THE REAL AND IMAGINARY PARTS OF THE INDEX OF REFRACTION. THE PARTICLES ARE
!! ASSUMED TO BE IN THE RAYLEIGH LIMIT.
!
! ARGUMENT IN:
! OMEGA: WAVENUMBER, UNITS: CM-1
! SOOT_VOLUME_FRAC: SOOT VOLUME FRACTION. NO UNITS
! PATH_LENGTH_CM: PHYSICAL PATH LENGTH. UNITS IN CM
! TEMP: TEMPERATURE IN KELVIN
!
! ARGUMENT OUT:
! X_PARTICLE: OPTICLE DEPTH DUE TO THE PRESENCE OF SOOT PARTICLE. NO UNITS.
!*-----------------------------------------------------------------------------

IMPLICIT NONE (TYPE,EXTERNAL)

! VARIABLES PASSED IN:

REAL(EB), INTENT(IN) :: OMEGA, PATH_LENGTH_CM, SOOT_VOLUME_FRAC, TEMP

! VARIBLES PASSED OUT: X_PARTICLE: PARTICLE OPTICAL DEPTH

REAL(EB), INTENT(OUT) :: X_PARTICLE

! LOCALS

REAL(EB) :: ABCO,FF,LAMBDA,RIN,RIK

LAMBDA = 10000._EB/OMEGA

! H. CHANG, T. T. CHARALAMPOPOULOS, DETERMINATION OF THE WAVELENGTH DEPENDENCE OF REFRACTIVE INDICES OF FLAME SOOT,
! PROCEEDINGS: MATHEMATICAL AND PHYSICAL SCIENCES 430 (1880) (1990) 577<96>591
RIN=1.811_EB + 0.1263_EB*log(LAMBDA) + 0.0270_EB*(log(LAMBDA))**2 + 0.0417_EB*(log(LAMBDA))**3;
RIK=0.5821_EB + 0.1213_EB*log(LAMBDA) + 0.2309_EB*(log(LAMBDA))**2 + 0.0100_EB*(log(LAMBDA))**3;

! ABSORPTION COEF. IS BASED UPON MEASUREMENTS OF DALZELL AND
! SAROFIM
IF (AEROSOL_AL2O3) THEN
   IF (TEMP > 2570._EB) THEN
      FF = 0.017_EB
   ELSEIF (TEMP < 500._EB) THEN
      FF = 5.E-6_EB
   ELSE
      FF = 0.00073_EB
   ENDIF
ELSE
    FF = 36.0_EB*PI*RIN*RIK/LAMBDA/((RIN**2-RIK**2+2.0_EB)**2+(2.0_EB*RIN*RIK)**2)
ENDIF
ABCO       = FF*SOOT_VOLUME_FRAC*1.E6_EB
X_PARTICLE = ABCO*PATH_LENGTH_CM*CM_TO_M


!------------------------------------------------------------------------------
RETURN
END SUBROUTINE POD

'''

