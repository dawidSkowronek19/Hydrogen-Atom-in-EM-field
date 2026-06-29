#include <iostream>
#include <vector>
#include <complex>
#include <fstream>
#include <filesystem>
#include <omp.h>


#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "./spectra/include/Spectra/SymEigsSolver.h"
#include "./spectra/include/Spectra/MatOp/SparseSymMatProd.h"





// ========== atomic units ==========
const double hbar = 1;
const double m=1;


const std::complex<double> I = {0.0, 1.0};

struct Position{
    double x, y, z;

    double sq_dist() {return x*x+y*y+z*z;}
};

struct Parameters{
    int nX, nY, nZ;
    Position r_start, r_end;
    double epsilon;
    double E, B;
    double omega;
    double q;

    double dx = (r_end.x-r_start.x)/(nX-1), dy=(r_end.y-r_start.y)/(nY-1), dz=(r_end.z-r_start.z)/(nZ-1);
};

Parameters parameters{
    100, 100, 200,
    {-8.0, -8.0, -15.0}, {8.0,8.0,15.0},
    1e-12,
    0.0001, 0.0001,
    1.0,
    -1.0
};

int L(int i, int j, int k)
{
    return i+parameters.nX*j +parameters.nX*parameters.nY*k;
}


double U(Position r, double omega=0.0)
{
    //return 0.5*m*omega*omega*r.sq_dist();
    return -1.0/sqrt(r.sq_dist() + parameters.epsilon);
}

// ===================== Potentials ====================
double phi(Position r)
{
    return -parameters.E*r.z;
}
Position A(Position r)
{
    return {-parameters.B*r.y, -parameters.B*r.y, 0.0};
}

Position dphi(Position r) //grad phi
{
    double dx=parameters.dx;
    double dy=parameters.dy;
    double dz=parameters.dz;
    
    double dphi_dx = (phi({r.x+dx, r.y, r.z})-phi({r.x-dx,r.y,r.z}))/(2.0*dx);
    double dphi_dy = (phi({r.x, r.y+dy,r.z})-phi({r.x,r.y-dy, r.x}))/(2.0*dy);
    double dphi_dz = (phi({r.x, r.y, r.z+dz})-phi({r.x,r.y,r.z-dz}))/(2.0*dz);

    return {dphi_dx, dphi_dy, dphi_dz};
}

double divA(Position r)
{
    double dx=parameters.dx;
    double dy=parameters.dy;
    double dz=parameters.dz;

    double dAx = (A({r.x+dx,r.y,r.z}).x-A({r.x-dx,r.y,r.z}).x)/(2.0*dx);
    double dAy = (A({r.x,r.y+dy,r.z}).y-A({r.x,r.y-dy,r.z}).y)/(2.0*dy);
    double dAz = (A({r.x,r.y,r.z+dz}).z-A({r.x,r.y,r.z-dz}).z)/(2.0*dz);

    return dAx+dAy+dAz;
}



class HamiltonianOperator {
private:
    int dim;
    Eigen::SparseMatrix<std::complex<double>> m_H;

    std::vector<std::complex<double>> m_diag;
    std::vector<std::complex<double>> m_x_plus, m_x_minus;
    std::vector<std::complex<double>> m_y_plus, m_y_minus;
    std::vector<std::complex<double>> m_z_plus, m_z_minus;

    double coeff_xx = -hbar*hbar/(2.0*m*parameters.dx*parameters.dx);
    double coeff_yy = -hbar*hbar/(2.0*m*parameters.dy*parameters.dy);
    double coeff_zz= -hbar*hbar/(2.0*m*parameters.dz*parameters.dz);

    double coeff_x=1.0/(2.0*m*parameters.dx);
    double coeff_y=1.0/(2.0*m*parameters.dy);
    double coeff_z=1.0/(2.0*m*parameters.dz);

    double coeff_glob=hbar*hbar/m *(1.0/(parameters.dx*parameters.dx)+1.0/(parameters.dy*parameters.dy)+1.0/(parameters.dz*parameters.dz));
    

    public:
    using Scalar = std::complex<double>;
    HamiltonianOperator(int dim_): dim(dim_) {}

    void computeConstMatrixes()
    {
        double dx = parameters.dx;
        double dy = parameters.dy;
        double dz = parameters.dz;
        double q = parameters.q;
        std::complex<double> cst = I*hbar*q;

        m_diag.assign(dim, 0.0);
        m_x_plus.assign(dim, 0.0); m_x_minus.assign(dim, 0.0);
        m_y_plus.assign(dim, 0.0); m_y_minus.assign(dim, 0.0);
        m_z_plus.assign(dim, 0.0); m_z_minus.assign(dim, 0.0);


        std::cout<<"Computing const matrixes... "<<std::flush;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=0; k<parameters.nZ; k++)
        {
            for (int j=0; j<parameters.nY; j++)
            {
                for (int i=0; i<parameters.nX; i++)
                {
                    double x = parameters.r_start.x + i*parameters.dx;
                    double y = parameters.r_start.y + j*parameters.dy;
                    double z = parameters.r_start.z + k*parameters.dz;

                    Position r={x,y,z};
                    int l = L(i,j,k);
                    double U_val = U(r);
                    Position A_val = A(r);
                    double divA_val = divA(r);
                    double phi_val = phi(r);

                    m_diag[l] = (coeff_glob+ U_val +q*phi_val+cst*divA_val*coeff_x*dx+q*q*(A_val.x*A_val.x+A_val.y*A_val.y+A_val.z*A_val.z)*coeff_x*dx);
                    
                    m_x_plus[l] = (coeff_xx+cst*A_val.x*coeff_x);
                    m_x_minus[l] = (coeff_xx-cst*A_val.x*coeff_x);
                    m_y_plus[l] = (coeff_yy+cst*A_val.y*coeff_y);
                    m_y_minus[l] = (coeff_yy-cst*A_val.y*coeff_y);
                    m_z_plus[l] = (coeff_zz+cst*A_val.z*coeff_z);
                    m_z_minus[l] = (coeff_zz-cst*A_val.z*coeff_z);
                }
            }
        }
        std::cout<<"DONE\n";
    }

/*
    void buildMatrix()
    {
        double dx=parameters.dx;
        double dy=parameters.dy;
        double dz=parameters.dz;
        double q = parameters.q;

        std::vector<Eigen::Triplet<std::complex<double>>> triplets;
        triplets.reserve(dim*7);
        for (int k=0; k<parameters.nZ; k++)
        {
            for (int j=0; j<parameters.nY; j++)
            {
                for (int i=0; i<parameters.nX; i++)
                {
                    double x = parameters.r_start.x + i*parameters.dx;
                    double y = parameters.r_start.y + j*parameters.dy;
                    double z = parameters.r_start.z + k*parameters.dz;

                    Position r={x,y,z};
                    int l = L(i,j,k);

                    std::complex<double> diagonal_val = (coeff_glob+ m_U[l]+q*m_phi[l]+I*q*hbar*m_divA[l]*coeff_x*dx+q*q*(m_Ax[l]*m_Ax[l]+m_Ay[l]*m_Ay[l]+m_Az[l]*m_Az[l])*coeff_x*dx);
                    std::complex<double> x_plus_val = (coeff_xx+I*q*hbar*m_Ax[l]*coeff_x);
                    std::complex<double> x_minus_val = (coeff_xx-I*q*hbar*m_Ax[l]*coeff_x);
                    std::complex<double> y_plus_val = (coeff_yy+I*q*hbar*m_Ay[l]*coeff_y);
                    std::complex<double> y_minus_val = (coeff_yy-I*q*hbar*m_Ay[l]*coeff_y);
                    std::complex<double> z_plus_val = (coeff_zz+I*q*hbar*m_Az[l]*coeff_z);
                    std::complex<double> z_minus_val = (coeff_zz-I*q*hbar*m_Az[l]*coeff_z);
                    
                    triplets.emplace_back(l,l,diagonal_val);

                    if (i<parameters.nX-1) triplets.emplace_back(l,l+1, x_plus_val);
                    if (i>0) triplets.emplace_back(l,l-1, x_minus_val);
                    
                    if (j<parameters.nY-1) triplets.emplace_back(l,l+parameters.nX, y_plus_val);
                    if (j>0) triplets.emplace_back(l,l-parameters.nX, y_minus_val);

                    if (k<parameters.nZ-1) triplets.emplace_back(l,l+parameters.nX*parameters.nY, z_plus_val);
                    if (k>0) triplets.emplace_back(l,l-parameters.nX*parameters.nY, z_minus_val);


                }
            }
        }
        m_H.resize(dim,dim);
        m_H.setFromTriplets(triplets.begin(), triplets.end());
        m_H.makeCompressed();

    }
    const Eigen::SparseMatrix<std::complex<double>> &get_matrix() const
    {
        return m_H;
    }
*/

    int rows() const { return dim; }
    int cols() const { return dim; }

    

    void perform_op(const Scalar* x_in, Scalar* y_out) const 
    {

        int N = parameters.nX*parameters.nY*parameters.nZ;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) 
        {
            y_out[i] = 0.0;
        }


        double dx=parameters.dx;
        double dy=parameters.dy;
        double dz=parameters.dz;
        double q = parameters.q;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=1; k<parameters.nZ-1; k++)
        {
            
            for (int j=1; j<parameters.nY-1; j++)
            {
                
                #pragma omp simd
                for (int i=1; i<parameters.nX-1;i++)
                {
                    int l = L(i,j,k);
                    Scalar res =0.0;

                    res+= x_in[l+1]*m_x_plus[l];
                    res+= x_in[l-1]*m_x_minus[l];

                    res+= x_in[l+parameters.nX]*m_y_plus[l];
                    res+= x_in[l-parameters.nX]*m_y_minus[l];

                    res+= x_in[l+parameters.nX*parameters.nY]*m_z_plus[l];
                    res+= x_in[l-parameters.nX*parameters.nY]*m_z_minus[l];
                    
                    res+= x_in[l]*m_diag[l];
                    
                    y_out[l]=res;
                }
            }
        }
    }
    
};



int main()
{
    omp_set_num_threads(8);

    
    int N = parameters.nX*parameters.nY*parameters.nZ;
    int eigenStatesNumber=8;
    HamiltonianOperator op(N);
    op.computeConstMatrixes();
   

    //for free matrix solver

    Spectra::SymEigsSolver<HamiltonianOperator> eigs(op, eigenStatesNumber, 2 * eigenStatesNumber+1);
    eigs.init();
    int nconv = eigs.compute(Spectra::SortRule::SmallestAlge);


    //for sparse matrix solver

    //op.buildMatrix();
    //Spectra::SparseSymMatProd<std::complex<double>> op_prod(op.get_matrix());
    //Spectra::SymEigsSolver<Spectra::SparseSymMatProd<std::complex<double>>> eigs(op_prod, eigenStatesNumber, 6 * eigenStatesNumber);

    //eigs.init();
    //int nconv = eigs.compute(Spectra::SortRule::SmallestAlge);

    if (eigs.info() == Spectra::CompInfo::Successful)
    {
        Eigen::VectorXcd eigenvalues = eigs.eigenvalues();
        Eigen::MatrixXcd eigenvectors = eigs.eigenvectors();

        std::string dirName="./outdir";
        std::filesystem::create_directories(dirName);
        std::ofstream eigenvaluesFile(dirName+"/eigenValues.dat");

        for (int state=0; state<eigenStatesNumber; state++)
        {
            eigenvaluesFile<<state<<" "<<eigenvalues(state).real()<<"\n";
            std::ofstream eigenvectorFile(dirName+"/eigenVector"+std::to_string(state)+".dat");
            for (int k=0; k<parameters.nZ; k++)
            {
                double z = parameters.r_start.z + k*parameters.dz;
                for (int j=0; j<parameters.nY; j++)
                {
                    double y = parameters.r_start.y + j*parameters.dy;
                    for (int i=0; i<parameters.nX;i++)
                    {
                        double x = parameters.r_start.x+i*parameters.dx;
                        std::complex<double> psi_l = eigenvectors(L(i,j,k), state);
                        double norm2 = psi_l.real()*psi_l.real() + psi_l.imag()*psi_l.imag();
                        eigenvectorFile<<x<<" "<<y<<" "<<z<<" "<<norm2<<"\n";
                       
                    }
                }
            }
        }
    }
    return 0;
}
