function [Global_Coordinate,IPM_Recon]=ADMMRGrad(Dist,Weight,mu_1,mu_2,admmit,rgradit)
[Size Size_b]=size(Dist);
Y=double(ones(Size,Size));
for i=1:Size
    for j=1:Size
        if(i==j)
            Y(i,j)=1-1/(Size);
        else
            Y(i,j)=-1/(Size);
        end
    end
end
DistanceSqu=Dist.*Dist;
IPM_Truth=-1/2*Y*DistanceSqu*Y;
%% Pre-process of iterations
v = zeros(Size,Size);
B=v;
C=B;
H_2=B;
H_1_1=zeros(Size,Size);
maxit=admmit;
E1=zeros(maxit,1);
E2=zeros(maxit,1);
E3=zeros(maxit,1);
E = zeros(maxit,1);
Identity=double(eye(Size));
diagind=(1:Size+1:Size*Size);
DistanceSqu=Dist.*Dist;
Edgeind=find(Weight==1);
H_1_2=zeros(Size,1);
[I, J]=find(Weight==1); %I and J are row and column index of Omega
thre = min(Size,20);
%% Main part of iteration
for i=1:maxit
    if(mod(i,100)==0)
        fprintf('ADMM Iteration %d.\n',i);
    end
    %%   Solve B via CG:
    tmpsqdist=zeros(Size,Size);
    tmpsqdist(Edgeind) = DistanceSqu(Edgeind)-H_1_1(Edgeind);
    RHS = mu_1*A_tADMM(tmpsqdist,-H_1_2,Edgeind,diagind)+mu_2*(C-H_2);
    RHS = reshape(RHS, Size*Size,1);
    [Bv,~] = pcg( @(X) LHS(X,I,J,Edgeind,diagind,mu_1,mu_2),RHS ,1e-8,[],[],[],B(:));
    B = reshape(Bv,Size,Size);
    %%%%   C = \argmin \|C - B - H_2\|, C is semi positive-definite.
    BE=B+H_2+1/mu_2*Identity;
    BE=0.5*(BE+BE');
    [V, D]=eigs(BE,thre,'lr');
    D=max(0.0,D);
    C=V*D*V';
    
    %%%%%%    H_1 = H_1 + (AB - D);
    [edgevalue,row_summations] = A(B,I,J,Edgeind);
    H_1_1(Edgeind)=H_1_1(Edgeind)+edgevalue(Edgeind)-DistanceSqu(Edgeind);
    tmperr(Edgeind) = edgevalue(Edgeind)-DistanceSqu(Edgeind);
    H_1_2=H_1_2+row_summations;
    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%   H_2 = H_2 + (B - H_2);
    H_2=H_2+(B-C);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %Step 5 Calculate the energy E1+E2
    %%%%%%%%%%%%%%%%%%%%%%
    E1(i)=0.5*mu_1*norm(tmperr,'fro')^2;%+norm(diag(D),1);
    E2(i)=0.5*mu_2*norm(B-C,'fro')^2;
    E3(i)=norm(diag(D),1);
    E(i) = E1(i)+E2(i);
    if(i>1)
       if(abs(E(i)-E(i-1))<1e-10)
           maxit=i;
           break;
       end
    end
end
%% Plotting the error of two terms\
figure;
plot(1:maxit,log(E1(1:maxit)),'b','LineWidth',2);
figure;
plot(1:maxit,log(E2(1:maxit)),'g','LineWidth',2);
figure
plot(1:maxit,log(E3(1:maxit)),'r','LineWidth',2);
%% Pre-process before iterations
% Get the x0 and u0 we need
D_Omega=DistanceSqu.*Weight;
X_l=C;
Objrank=3;
[U_l, Sigma,V_l]=svds(X_l,Objrank);
maxit=rgradit;
[I, J]=find(Weight==1);
diagind=1:Size+1:Size*Size;
Edgeind=find(Weight==1);
Identity=eye(Size);
X_b=X_l;
G_b=zeros(Size);
for i=1:maxit
    if(mod(i,100)==0)
        fprintf('RGrad Iteration %d.\n',i);
    end
    [edgevalue, row_summations]=A(X_l,I,J,Edgeind);
    tmpdist=D_Omega-edgevalue;
    tmpsum=-row_summations;
    % E1(i)=norm(tmpdist,'fro')+norm(tmpsum,2);
    G_l=A_t(tmpdist,tmpsum,Edgeind,diagind);
    alpha_l=0.5;
    % E2(i)=alpha_l;
    %% Barzilai-Borwein method
    s=X_l-X_b;
    y=P_sl(G_l-G_b,U_l,V_l);
    sy=abs(trace(s*(y')));
    % E1(i)=sy;
    if sy>0
        if mod(i,2)==0
            alpha_l=norm(s,'fro')^2/sy;
        else
            alpha_l=sy/(norm(y,'fro')^2);
        end
    end
    alpha_l=min(max(alpha_l,1e-8),1e+5);
    Z_l=alpha_l*G_l;
    E1(i)=norm(Z_l,'fro');
    Y_1=(Identity-U_l*U_l')*Z_l*V_l;
    [Q_1, R_1]=qr(Y_1,0);
    Comp=Sigma+U_l'*Z_l*V_l;
    Zero=zeros(Objrank);
    M_l=[Comp R_1';R_1 Zero];
    [U_1,Sigma,V_1]=svds(M_l,Objrank);
    U_l=[U_l Q_1]*V_1;
    V_l=U_l;
    X_b=X_l;
    G_b=G_l;
    X_l=U_l*Sigma*V_l';
    err=norm(X_l-X_b,'fro');
    if err<1e-12
        maxit=i;
        break
    end
end
figure;
plot(1:maxit,log(E1(1:maxit)),'b','LineWidth',2);
%% Get the solution of inner-product matrix IPM_Recon and follow the canonical MDS method
IPM_Recon=X_l;
IPM_err=norm(IPM_Truth-IPM_Recon,'fro');
[V, D]=eigs(IPM_Recon,Size);
SortTmp=diag(D);
[DD,IJ]=sort(SortTmp,1,'ascend');
V=V(:,IJ);
D=diag(DD);
V=V(:,Size-2:Size);
D=D(Size-2:Size,Size-2:Size);
Global_Coordinate=V*sqrt(D);
Global_Coordinate=real(Global_Coordinate);
DistRecon=zeros(Size,Size);%
for index_1=1:Size%
    DistRecon(index_1,:)=sqrt(sum((bsxfun(@minus,Global_Coordinate(index_1,:),Global_Coordinate)).^2,2));
end
IPM_relative_err = IPM_err/norm(IPM_Truth,'fro');
end
function [edgevalue, row_summations]=A(X,I,J,Edgeind)
tmp=zeros(size(X));
B_diag=diag(X);
tmp(Edgeind)=B_diag(I)+B_diag(J)-2*X(Edgeind);
edgevalue=tmp;
row_summations=sum(X,2);
end
function X=A_t(edgevalue,row_summations,Edgeind,diagind)
[Size Size_b]=size(edgevalue);
X=zeros(Size);
X(Edgeind)=-edgevalue(Edgeind);
X(diagind)=-sum(X,2);
Q=repmat(row_summations,1,Size)+repmat(row_summations.',Size,1);%
Q(diagind)=0.5*Q(diagind);
X=X+Q;
end
function X = A_tADMM(edgevalue,row_summations,Edgeind,diagind)
[Size Size_b]=size(edgevalue);
X = zeros(size(edgevalue));
X(Edgeind)=-edgevalue(Edgeind);
X(diagind)=-sum(X,2);
X = X + repmat(row_summations,1,Size);
end
function LX = LHS(X,I,J,Edgeind,diagind,mu_1,mu_2)
Length = length(X);
X = reshape(X,sqrt(Length),sqrt(Length));
[edgevalue,row_summations] = A(X,I,J,Edgeind);
LX = A_tADMM(edgevalue,row_summations,Edgeind,diagind);
LX = mu_1*LX + mu_2*X;
LX = reshape(LX,Length,1);
end
function X=P_sl(Z,U_l,V_l)
X=U_l*U_l'*Z+Z*V_l*V_l'-U_l*U_l'*Z*V_l*V_l';
end