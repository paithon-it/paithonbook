---
titolo_ricerca: "Tensori e autograd in PyTorch: dati e derivate"
descrizione: "Che cosa sono i tensori in PyTorch, come si creano e si usano su
  CPU e GPU, e come autograd calcola le derivate al posto nostro durante
  l'addestramento."
---
# Tensori e autograd

In PyTorch ogni cosa è un tensore: l'immagine da classificare, la frase
tradotta in numeri e anche i pesi, i numeri che la rete conserva al suo interno
e corregge mentre impara. Accanto ai tensori c'è un secondo protagonista, meno
visibile ma decisivo: **autograd**, il meccanismo che registra le operazioni
mentre vengono eseguite e ne calcola le derivate. Senza autograd una rete non
potrebbe imparare, perché sono quelle derivate a dire come correggere i pesi.

## Che cos'è un tensore

Nella {doc}`sezione di algebra lineare </Matematica/algebra-lineare>` abbiamo
già incontrato scalari, vettori e matrici, cioè un numero solo, una fila di
numeri e una tabella di numeri. [Il tensore è il passo successivo: la stessa
idea, estesa a quante direzioni si vuole]{.pt-matita}. A ogni passo si aggiunge
una direzione lungo cui disporre i numeri, e ciascuna di queste direzioni si
chiama **asse**. Qui la parola ha un significato diverso da quello che ha nei
grafici: sull'asse di un grafico si legge un valore, mentre lungo l'asse di un
tensore si conta una posizione.

```{figure} ../figures/tensori-scala.svg
:name: fig-tensori-scala
:alt: "Quattro oggetti in fila, collegati da frecce, ciascuno con sotto il nome e la sua forma: un singolo quadrato (scalare, rank 0), una riga di quattro celle (vettore, rank 1, forma (4,)), una griglia 3 per 3 (matrice, rank 2, forma (3, 3)) e una pila di tre griglie 3 per 3 (tensore 3D, rank 3, forma (3, 3, 3))."
:width: 90%

La scala dei tensori. Ogni gradino aggiunge un asse: da un numero solo, a una
fila, a una griglia, a una pila di griglie.
```

`````{tab} Elementare

Un tensore è un contenitore di numeri con un certo numero di "assi", cioè di
coordinate che servono per trovare uno dei numeri che contiene
({numref}`fig-tensori-scala`):

- un numero solo (per esempio la temperatura, $23{,}5$) è un tensore a zero
  assi: uno *scalare*;
- una fila di numeri (i voti di uno studente) è un tensore a un asse: un
  *vettore*;
- una tabella di numeri (i pixel di una foto in scala di grigi) è un tensore a
  due assi: una *matrice*;
- una pila di tabelle (una foto a colori, con una griglia per il rosso, una per
  il verde e una per il blu) è un tensore a tre assi.

Gli assi di un tensore si contano chiedendosi quante coordinate servono per
arrivare a un numero preciso. Per il voto di uno studente, ad esempio, basta la
sua posizione nella fila, una coordinata sola. Per un pixel della foto a
colori ne servono tre: quale colore, quale riga e quale colonna. Per la
temperatura non ne serve nessuna, perché il numero è uno solo.

Conviene imparare due termini in inglese, perché sono quelli che si
incontrano nei testi e nel codice. Il numero di assi è ciò che molti testi
chiamano **rank** (in PyTorch si legge con `ndim`); le lunghezze lungo ciascun
asse, prese insieme, formano la **shape**, in italiano "forma" (`shape` nel
codice).

In PyTorch una foto a colori di $256 \times 256$ pixel è un tensore di shape
$(3, 256, 256)$, quindi di rank 3, e l'asse dei tre colori precede le due
misure della griglia. Si tratta di una convenzione (altre librerie mettono i
colori in fondo), ed è bene ricordarla: quando un tensore non ha la forma che
ci si aspetta, la prima cosa da sospettare è l'ordine degli assi invertito.

La scala non si ferma alla foto singola. Le immagini si passano alla rete a
gruppi, trentadue per volta, e nel codice il gruppo si chiama *batch*. Il batch
aggiunge un asse suo, e la shape diventa $(32, 3, 256, 256)$: per arrivare a un
pixel servono quattro coordinate (quale foto, quale colore, quale riga, quale
colonna). È la forma dei tensori con cui si lavora tutti i giorni.

Una cosa, però, resta uguale a ogni gradino della scala: dentro un tensore i
numeri sono tutti dello stesso tipo, tutti interi oppure tutti con la virgola, e
i due tipi non si mescolano.

`````

`````{tab} Superiore

Formalmente, un tensore di rank $r$ è un array multidimensionale i cui elementi
si individuano con $r$ indici, $T_{i_1 i_2 \dots i_r}$. Due attributi lo
caratterizzano:

- il **rank** (o numero di assi) $r$, che in PyTorch si legge con `t.ndim` o
  `t.dim()`. Non va confuso con il rango di una matrice, cioè il massimo numero
  di righe linearmente indipendenti: una matrice $3 \times 3$ ha rank 2 come
  tensore e può avere rango 1;
- la **shape** $(n_1, n_2, \dots, n_r)$, la dimensione lungo ciascun asse
  (`t.shape`).

Scalare, vettore e matrice sono i casi $r = 0, 1, 2$, mentre nel deep learning
si lavora di continuo con rank più alti. In PyTorch, ad esempio, un *batch* di
immagini RGB è un tensore $(B, C, H, W)$, quindi di rank 4, i cui assi sono
nell'ordine gli esempi del batch, i canali, l'altezza e la larghezza (la
documentazione di PyTorch indica il primo asse con $N$). Questo ordine si chiama
*channels-first*, e differisce dall'ordine $(B, H, W, C)$ adottato da altre
librerie.

Si noti che il termine non ha qui il significato che ha in matematica, dove un
tensore porta con sé regole di trasformazione tra sistemi di coordinate: in
PyTorch indica soltanto la struttura dati, un array $n$-dimensionale con un
`dtype` omogeneo (`float32`, `int64`, …).

`````

## Creare tensori e farci i conti

Un tensore si può creare in tre modi: scrivendo i numeri a mano in una lista
Python, facendolo riempire a PyTorch (con `zeros`, `ones` o `randn`), oppure
partendo da un array di NumPy, la libreria di calcolo numerico della
{doc}`sezione su NumPy </Python/numpy>`. PyTorch e NumPy sono così compatibili
che, con `torch.from_numpy`, si scambiano i dati senza nemmeno copiarli.

```python
import numpy as np
import torch

s = torch.tensor(3.14)                     # scalare, rank 0
v = torch.tensor([1.0, 2.0, 3.0])          # vettore, rank 1
M = torch.tensor([[1., 2.], [3., 4.]])     # matrice, rank 2
A = torch.from_numpy(np.ones(3))           # da NumPy, senza copiare i dati

M.shape        # torch.Size([2, 2])
M.dtype        # torch.float32

torch.zeros(2, 3)        # matrice 2x3 di zeri
torch.ones(5)            # vettore di uno
torch.randn(3, 3)        # sorteggiati da una normale standard, N(0, 1)
torch.arange(0, 10, 2)   # da 0 a 10 di 2 in 2, 10 escluso: tensor([0, 2, 4, 6, 8])
```

Le ultime quattro righe creano tensori già riempiti, senza che si debbano
scrivere i numeri a mano. La terza, `randn`, estrae i numeri da una normale
standard $\mathcal{N}(0, 1)$, centrata sullo zero e con deviazione standard
uno, ed è un modo semplice di ottenere valori casuali, come quelli da cui parte
una rete.

Sui tensori valgono le operazioni dell'algebra lineare che già conosciamo
(somma, prodotto per scalare, prodotto fra matrici), e ogni riga viene eseguita
nel momento in cui la scrivi, come in NumPy.

```python
a = torch.tensor([1., 2., 3.])
b = torch.tensor([10., 20., 30.])

a + b            # tensor([11., 22., 33.])
a * b            # prodotto elemento per elemento
a.sum()          # tensor(6.)  -> calcolato SUBITO
a @ b            # prodotto scalare: 1·10 + 2·20 + 3·30 = tensor(140.)
a.reshape(3, 1)  # nuova forma: gli stessi numeri in colonna, 3x1
```

`````{tab} Elementare

Ogni riga restituisce subito il suo risultato, e così ogni passaggio si può
controllare come su una calcolatrice, senza dover "avviare" niente.

Il simbolo `@` indica il prodotto fra matrici. Su due vettori come questi il
prodotto si riduce al suo caso più semplice: moltiplica i numeri a due a due
e somma i risultati ($1 \cdot 10 + 2 \cdot 20 + 3 \cdot
30 = 140$). Questa operazione si chiama prodotto scalare.

Il broadcasting, che conosciamo già da NumPy, funziona qui allo stesso modo.
Se scrivi `a + 5`, PyTorch somma $5$ a *ciascuno* dei tre numeri e restituisce
`tensor([6., 7., 8.])`. Si comporta come un insegnante che aggiunge lo stesso
bonus a tutti i compiti della classe: scrive la regola una volta sola, e non la
ripete per ogni studente.

Lo stesso meccanismo vale anche fra due tensori, purché le loro forme siano
compatibili. Ad esempio, a una tabella di tre righe per quattro colonne si può
sommare una fila di quattro numeri, che viene ripetuta su ciascuna delle tre
righe. Il confronto fra le forme parte dall'ultimo asse, quello delle colonne, e
procede all'indietro. Alla stessa tabella, quindi, non si può sommare una fila
di *tre* numeri, anche se le righe sono tre: la fila si allinea alle colonne,
e le colonne sono quattro. Né si può sommare una fila di tre numeri a una di
quattro: in entrambi i casi PyTorch si ferma con un errore.

I numeri di un tensore sono disposti uno dopo l'altro, come le lettere di un
testo scritto senza interruzioni su una striscia di carta; la forma è soltanto
l'istruzione che dice ogni quanti numeri andare a capo. Cambiare forma, allora,
non sposta nessun numero: si va a capo in un punto diverso, e la striscia resta
quella di prima. Per questo `a.reshape(3, 1)` non costa quasi nulla, e per la
stessa ragione un array di NumPy e un tensore di PyTorch possono leggere la
stessa striscia senza farne una copia. C'è però un'avvertenza: se uno dei due
cambia un numero della striscia, il numero cambia anche per l'altro.

Per cambiare forma PyTorch ha due comandi, `reshape` e `view`, e la striscia
spiega perché ne servono due: alcune letture non si possono ottenere dalla
striscia così com'è. Prendi le righe di quel testo una sì e una no: le righe
scartate sono ancora lì, in mezzo a quelle che hai preso. Ciascuna riga rimasta
si può tagliare in due metà, e le due metà si possono rimettere insieme, perché
ogni riga occupa un tratto continuo della striscia. Leggere tutte le righe prese
come un'unica riga continua, invece, non si può, perché fra una riga e la
successiva c'è quella che hai saltato.

Per tagliare le righe basta indicare la forma nuova, senza spostare niente; per
ottenere la riga continua bisogna copiare i numeri su un'altra striscia.
[`reshape` fa la copia senza avvisare quando serve, mentre `view` non
copia mai e, quando la copia sarebbe necessaria, si ferma con un
errore]{.pt-matita}. Di solito va bene `reshape`; `view` si sceglie quando si
vuole la certezza che la striscia sia la stessa, e che un numero cambiato da una
parte cambi anche dall'altra.

`````

`````{tab} Superiore

Sulla CPU il passaggio fra NumPy e PyTorch non comporta copie:
`torch.from_numpy(arr)` e `t.numpy()` restituiscono rispettivamente un tensore e
un array che condividono la memoria con l'oggetto di partenza, per cui
modificare l'uno modifica l'altro. `torch.tensor(arr)`, invece, copia i
dati. Il metodo `t.numpy()` richiede un tensore che stia sulla CPU e sia fuori
dal grafo di autograd, e la chiamata completa è quindi
`t.detach().cpu().numpy()`, come nella sezione sui
{doc}`tre errori più comuni <errori-comuni>`.

Le regole di broadcasting sono quelle di NumPy: gli assi si allineano a partire
da destra, e le dimensioni compatibili (uguali, o pari a 1) si espandono
virtualmente. Ad esempio, la somma di una matrice $(3, 4)$ e di un vettore
$(4,)$ produce una matrice $(3, 4)$. Il prodotto matriciale si scrive `@` (cioè
`torch.matmul`) e ha la stessa semantica di NumPy anche sui vettori di rank 1;
in particolare, `a @ b` tra due vettori restituisce direttamente il prodotto
scalare, senza bisogno di reshape.

Quando la disposizione dei dati lo permette, il metodo `reshape` restituisce una
**vista** (*view*), un tensore che legge la stessa memoria in un modo diverso;
altrimenti copia senza avvisare. Al contrario, [`t.view(...)`
restituisce soltanto viste e, quando la vista non è possibile, solleva un errore
invece di copiare]{.pt-matita}.

La condizione per ottenere la vista non è la contiguità, come si legge spesso,
ma la compatibilità della nuova forma con gli **stride** esistenti, cioè con il
numero di elementi di cui ci si sposta in memoria per avanzare di una posizione
lungo ciascun asse. Di conseguenza, spezzare o fondere assi già contigui fra
loro riesce anche su un tensore non contiguo. Ad esempio, se `x` è $(8,4)$ e
`y = x[::2]` (quindi $(4,4)$ con stride $(8,1)$, non contiguo),
`y.view(4, 2, 2)` riesce e condivide la memoria, mentre `y.view(16)` solleva un
errore.

```python
x = torch.arange(32.).reshape(8, 4)   # contigua
y = x[::2]                            # una riga sì e una no
print(y.shape, y.stride(), y.is_contiguous())
print(y.view(4, 2, 2).data_ptr() == y.data_ptr())   # passa, stessa memoria
try:
    y.view(16)                        # fonde righe lontane in memoria
except RuntimeError as e:
    print(type(e).__name__)
print(y.reshape(16).data_ptr() == y.data_ptr())     # reshape ha copiato
```

```text
torch.Size([4, 4]) (8, 1) False
True
RuntimeError
False
```

Il messaggio d'errore dice la stessa cosa per esteso, con queste parole: *view
size is not compatible with input tensor's size and stride (at least one
dimension spans across two contiguous subspaces). Use `.reshape(...)`
instead.*

Molte operazioni esistono anche nella variante *in-place*, che modifica il
tensore senza crearne uno nuovo e si riconosce dal trattino basso in fondo al
nome (`t.add_(1)`, `t.zero_()`). Queste varianti risparmiano memoria, ma sui
tensori tracciati da autograd vanno evitate.

`````

## Lo stesso codice su CPU e GPU

Ogni tensore si trova su un **device**, cioè su un dispositivo di calcolo. Il
dispositivo predefinito è la CPU; per spostare il tensore su una GPU, se ce n'è
una, basta una chiamata a `.to()`. Il resto del codice non cambia, a patto che
i tensori che partecipano alla stessa operazione stiano sullo stesso
dispositivo.

```python
# se una scheda grafica c'è usa quella, altrimenti la CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

M = torch.randn(1000, 1000)   # una matrice grande: un milione di numeri
M = M.to(device)              # trasloca dove dice `device`
prodotto = M @ M              # calcolato dove vive il tensore
print(prodotto.shape, prodotto.device)
# su una macchina senza scheda grafica: torch.Size([1000, 1000]) cpu
```

La prima istruzione è una scelta scritta in modo compatto, e si legge da
sinistra: prendi `"cuda"` *se* c'è una scheda utilizzabile, *altrimenti*
`"cpu"`. Quasi ogni programma PyTorch comincia così. L'ultima istruzione
stampa il dispositivo su cui si trova il risultato: `cpu` su una macchina senza
scheda grafica, `cuda:0` su un computer con una scheda NVIDIA.

La matrice ha mille righe e mille colonne perché su matrici piccole la
differenza fra i due dispositivi non si nota: il vantaggio della scheda grafica
emerge quando i calcoli da eseguire sono molti.

`````{tab} Elementare

La regola è una sola: i calcoli avvengono dove si trovano i numeri. Se il
tensore è sulla CPU, a calcolare è la CPU; se lo sposti sulla scheda grafica,
calcola la scheda, che per le moltiplicazioni tra matrici grandi può essere
decine o centinaia di volte più veloce. Una GPU, infatti, è stata progettata per
eseguire migliaia di piccole operazioni in parallelo (in origine, i pixel dei
videogiochi).

Due tensori possono entrare nello stesso calcolo soltanto se stanno sullo
stesso dispositivo, e se non ci stanno bisogna prima spostarne uno. Lo
spostamento, però, richiede tempo: il collegamento fra la memoria del computer
e quella della scheda è lento rispetto alla velocità con cui la scheda esegue i
calcoli. Chi porta i numeri avanti e indietro a ogni riga perde quindi nel
viaggio più tempo di quanto ne guadagni nel calcolo, come chi attraversa la
cucina una volta per ogni singolo ingrediente.

Per questo [PyTorch non sposta i dati di propria iniziativa e preferisce
fermarsi con un errore]{.pt-matita}: sei tu a dover decidere ogni spostamento,
e lo spostamento deve restare scritto nel codice, dove puoi vederlo.

`````

`````{tab} Superiore

Lo schema consueto consiste nel definire `device` una volta sola, all'inizio, e
nello spostare modello e batch con `.to(device)`; su Apple Silicon il device si
chiama `"mps"`. [Un'operazione tra tensori che stanno su device diversi solleva
un errore esplicito]{.pt-matita}, perché PyTorch non esegue trasferimenti
impliciti, che nasconderebbero dei costi. Su una scheda discreta, infatti, il
trasferimento attraversa il bus PCIe ed è lento rispetto al calcolo. Su Apple
Silicon la memoria è unificata, ma l'uso misto non è comunque consentito.

Fanno eccezione i tensori a zero assi che stanno sulla CPU: PyTorch li tratta
come scalari e li combina senza errori con un tensore che sta su un altro
device, mentre lo stesso valore, messo in un tensore a un asse, solleva un
errore. L'eccezione non vale nel verso opposto: un tensore a zero assi che sta
sulla GPU, sommato a un tensore sulla CPU, solleva anch'esso un errore.

Sull'hardware, le moltiplicazioni tra matrici che scriviamo in Python diventano
migliaia di prodotti scalari eseguiti in parallelo dai kernel di cuBLAS (le
convoluzioni passano invece da cuDNN). È questo il motivo per cui le GPU,
progettate per la grafica, sono diventate lo strumento di calcolo del deep
learning.

A parte gli spostamenti con `.to()`, il codice resta lo stesso; cambiano la
velocità e, di pochissimo, i risultati numerici. Sulla GPU, infatti, le somme si
eseguono in un ordine diverso. Inoltre, sulle GPU NVIDIA da Ampere in poi le
convoluzioni usano di default il formato TF32, che arrotonda gli ingressi a
dieci bit di mantissa (`torch.backends.cudnn.conv.fp32_precision` vale
`"tf32"`). Perciò la documentazione di PyTorch avverte che fra CPU e GPU i
risultati possono differire anche a parità di seme.

`````

## Autograd: la derivata calcolata da sola

Addestrare una rete significa modificare i suoi parametri $\theta$, cioè i
pesi, finché l'errore che la rete commette, misurato dalla loss
$\mathcal{L}(\theta)$, non diventa piccolo.

Per sapere in quale verso modificare ciascun parametro serve il gradiente
$\nabla_\theta\mathcal{L}$, che raccoglie le derivate parziali
$\partial\mathcal{L}/\partial\theta_k$, una per parametro. Sono le derivate
dell'analisi, calcolate però rispetto ai parametri: a spostarsi di poco è il
parametro, e non il dato in ingresso. La $k$-esima derivata dice che cosa
succede alla loss se si aumenta appena il solo parametro $\theta_k$: se la loss
sale o scende, e di quanto. Per ridurre l'errore, quindi, si sposta ogni
parametro dalla parte in cui la loss scende, cioè in verso opposto al segno
della sua derivata.

In una rete con milioni di pesi è impensabile calcolare queste derivate a
mano, e per questo si ricorre alla **differenziazione automatica**
(*autodiff*), che affida il calcolo delle derivate al programma stesso.

```{figure} ../figures/extra-backpropagation-spiegata.svg
:name: fig-autograd-due-passate
:alt: "Una rete con tre neuroni in ingresso, due nello strato nascosto e uno in uscita, percorsa in due sensi. Sotto, due frecce opposte: quella verso destra è etichettata «forward: dati verso previsione», quella verso sinistra «backward: errore verso correzioni». Accanto al neurone d'uscita, dei raggi segnalano l'errore commesso."
:width: 96%

I due sensi di marcia: all'andata i dati attraversano la rete e producono una
previsione, al ritorno l'errore risale la stessa strada e diventa una
correzione per ogni peso incontrato.
```

Una rete è una composizione di strati, ognuno dei quali trasforma l'uscita del
precedente, e il calcolo che va dall'ingresso all'uscita si chiama
**passata in avanti** (*forward pass*). La {numref}`fig-autograd-due-passate`
non mostra però un fatto che spiega un comportamento di PyTorch altrimenti
sorprendente: per poter percorrere la rete all'indietro, durante l'andata
bisogna conservare dei valori.

Durante la passata in avanti autograd conserva i valori intermedi di ogni
strato, detti attivazioni, perché la passata all'indietro li userà di nuovo per
calcolare le derivate. La memoria occupata durante l'andata cresce quindi con la
profondità della rete e con il numero di esempi che la attraversano insieme.

Vediamo come si attiva questo meccanismo sull'esempio più piccolo possibile,
con un solo numero al posto di una rete, in modo che il risultato si possa
controllare a mente. La prima istruzione chiede a PyTorch di seguire `x`; le due
successive eseguono un calcolo e avviano la passata all'indietro.

```python
x = torch.tensor(3.0, requires_grad=True)   # "osserva questo tensore"
                                            # il .0 serve: su un intero PyTorch
                                            # si rifiuta di tenere le derivate

y = x**2 + 2*x            # y = x² + 2x: il grafo si costruisce da solo
y.backward()              # passata all'indietro

x.grad                    # la derivata di y in x=3  ->  tensor(8.)
```

Nel calcolo, `x` compare in due punti, una volta elevata al quadrato e una
volta moltiplicata per due. Dal numero di partenza al risultato ci sono quindi
due percorsi separati, e la {numref}`fig-nastro-autograd` li percorre nei due
sensi.

```{figure} ../figures/nastro-si-riavvolge.svg
:name: fig-nastro-autograd
:alt: "Il grafo del conto y uguale a x al quadrato più due x, con x che vale 3. A sinistra il riquadro di x, da cui partono due frecce verso due operazioni: quella in alto moltiplica x per x, quella in basso moltiplica x per 2; le due si ritrovano nel riquadro di y a destra. All'andata lungo le frecce compaiono i valori 3 e 3, poi 9 e 6, e y vale 15; sotto ciascuna operazione compare un appunto tratteggiato, 3 per il quadrato e 2 per il ramo lineare. Al ritorno le frecce si percorrono al contrario partendo da 1 dal fondo, e ogni appunto lascia il posto al proprio conto: uno per due per tre uguale sei nel ramo del quadrato, uno per due uguale due in quello lineare. In basso a sinistra il contatore x.grad resta vuoto finché i due contributi, 6 e 2, non si sono sommati, e riceve 6 più 2 uguale 8 in una volta sola. Una riga in fondo ricorda che gli appunti dell'andata li consuma il ritorno, e che per riavvolgere una seconda volta bisogna rifare l'andata oppure chiedere prima che restino."
:width: 100%

Lo stesso calcolo percorso nei due sensi. All'andata ogni operazione salva il
valore che servirà alla sua derivata; al ritorno quel valore viene riletto e
liberato, e `x`, che compare in due punti, riceve un contributo per ciascuno:
$6$ dal ramo del quadrato e $2$ da quello lineare, e la loro somma è l’$8$ che
`x.grad` restituisce.
```

`````{tab} Elementare

Accanto al foglio dei conti c'è un registratore, che annota ogni operazione
mentre la esegui. `requires_grad=True` lo accende su `x`, e da quel momento ogni
operazione che parte da quel numero viene registrata sul nastro. `y.backward()`
riavvolge il nastro e lascia in `x.grad` la derivata esatta, cioè di quanto
cambia il risultato al variare di quell'ingresso.

Il riavvolgimento riesce perché sul nastro non c'è mai un calcolo difficile, ma
soltanto operazioni elementari come un'elevazione al quadrato, una
moltiplicazione o una somma, e la derivata di ciascuna si conosce a memoria,
come una tabellina. Il registratore parte dalla fine con il numero $1$ in mano:
è la derivata del risultato rispetto a sé stesso, perché se il risultato si
sposta di un poco, si sposta proprio di quel poco.
Poi, per ogni operazione che rilegge, moltiplica il numero che ha per la
derivata di quell'operazione e passa il prodotto all'operazione precedente.
Quando arriva all'inizio del nastro, il numero che ha è la derivata dell'intero
calcolo, ottenuta rileggendo soltanto le operazioni eseguite, una alla volta.

Le operazioni annotate, insieme alle frecce che indicano quale risultato entra
in quale operazione, formano il *grafo* computazionale. Finché ogni numero
serve una volta sola il grafo è una semplice fila, che si biforca appena un
numero entra in due operazioni.

Nel conto $y = x^2 + 2x$ con $x$ che vale $3$, dal nastro esce $8$. Un numero
molto vicino si ottiene anche a mano, spostando $x$ da $3$ a $3{,}01$: $y$ sale
da $15$ a $15{,}0801$, cioè aumenta di $0{,}0801$ per uno spostamento di
$0{,}01$, e il rapporto fra i due numeri vale otto e un centesimo. Quel
centesimo in più dipende dallo spostamento, che non era abbastanza piccolo:
fermandosi a $3{,}001$ l'eccesso scende a un millesimo, e più lo spostamento
si accorcia, più il rapporto si avvicina a otto tondo. Dal nastro,
invece, esce l'otto senza approssimazioni, e senza che nessuno abbia scritto la
formula della derivata.

È il verso del riavvolgimento a decidere il costo. [Il nastro si riavvolge una
volta sola, e da quell'unica passata all'indietro si ottiene l'effetto di tutti
i pesi insieme]{.pt-matita}: che i pesi siano mille o un milione, la passata
resta una. Chi non ha il registratore deve procedere al contrario: sposta di
poco un peso, rifà tutto il calcolo in avanti, guarda di quanto si è spostato il
risultato e poi ricomincia con il peso successivo. In questo modo ottiene
risposte soltanto approssimate, come l'otto e un centesimo dell'esempio, e gli
serve una passata per ogni peso. Con un milione di pesi, la differenza fra una
passata e un milione di passate separa un addestramento che si può fare da uno
che non si può fare.

Un numero può comparire in più punti dello stesso conto, e allora compare più
volte anche sul nastro. Il registratore non sceglie uno dei punti: per ciascuno
annota di quanto quel punto ha spostato il risultato, e alla fine somma i
contributi. Nell'esempio sono $6$ dal quadrato, perché un quadrato cresce del
doppio del suo numero e il numero è tre, e $2$ dal doppio, perché raddoppiare un
numero raddoppia anche ogni suo spostamento. Il registratore somma anche nel
taccuino su cui deposita il risultato, `x.grad`, ma per un'altra ragione:
PyTorch è progettato così, e il taccuino non si cancella da solo.

La prima volta capita a tutti di rifare il calcolo da capo e di chiedere di
nuovo la derivata senza aver svuotato `x.grad`: il risultato è $16$ invece di
$8$. Per questo, nel ciclo di addestramento, il taccuino si azzera prima di
ogni passo.

Il nastro, a differenza del taccuino, si consuma mentre lo riavvolgi, perché il
viaggio di ritorno cancella gli appunti presi all'andata. Lo stesso nastro,
quindi, non si può riavvolgere due volte, a meno di chiedere in anticipo che gli
appunti restino; in quel caso, però, gli appunti occupano memoria fino alla
fine, e non conviene chiederlo per abitudine.

Il registratore, inoltre, deposita le derivate soltanto sui numeri che gli è
stato chiesto di seguire, quelli creati con `requires_grad=True`. Sui
risultati calcolati lungo il percorso, come `y`, il taccuino resta vuoto.

Infine, ci sono operazioni da cui il registratore, rileggendole, non ricava
nessuna informazione: ad esempio arrotondare a un numero intero, o indicare la
posizione del numero più grande di una fila. Se si sposta di poco l'ingresso,
l'uscita di queste operazioni non cambia, quindi la derivata è zero, e i numeri
che stanno prima di quell'operazione non ricevono nessuna indicazione su come
correggersi.

`````

`````{tab} Superiore

Autograd implementa la differenziazione automatica in modalità inversa
(*reverse-mode autodiff*). Ogni operazione su tensori con `requires_grad=True`
aggiunge un nodo al grafo computazionale, che si costruisce durante
l'esecuzione; `y.backward()` percorre il grafo a ritroso applicando la regola
della catena vista nella {doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`:

$$
\frac{\partial \mathcal{L}}{\partial \theta}
= \sum_{j=1}^{m} \frac{\partial \mathcal{L}}{\partial z_j}\,
  \frac{\partial z_j}{\partial \theta},
\qquad \text{cioè} \qquad
\nabla_{\theta} \mathcal{L}
= \left( \frac{\partial \mathbf{z}}{\partial \theta} \right)^{\!\top}
  \nabla_{\mathbf{z}} \mathcal{L},
$$

dove $\mathbf{z} \in \mathbb{R}^m$ raccoglie $m$ quantità intermedie che
dipendono dai $p$ parametri contenuti in $\theta$ e attraverso cui passa *ogni*
dipendenza di $\mathcal{L}$ da $\theta$; un termine come
$\lambda\lVert\theta\rVert^2$, che arriva a $\mathcal{L}$ per un'altra strada,
si somma a parte. La matrice $\partial \mathbf{z} / \partial \theta \in
\mathbb{R}^{m \times p}$ contiene le derivate delle quantità intermedie (è la
Jacobiana), e $\nabla_{\mathbf{z}} \mathcal{L}$ è il gradiente già calcolato a
valle. Applicata lungo tutto il grafo, questa regola è precisamente l'algoritmo
di {doc}`backpropagation </RetiNeurali/backpropagation>`.

La forma vettoriale mostra due aspetti che una catena a un solo cammino non
mette in luce, e sono quelli che contano nella pratica. Il primo è la
trasposta: la modalità inversa non costruisce mai la Jacobiana, ma calcola
direttamente il prodotto fra la sua trasposta e il vettore che arriva da valle
(un *vector-Jacobian product*, uno per nodo). Sia $\mathbf{J}$ la Jacobiana
dell'intera funzione, dai $p$ parametri alle sue $q$ uscite. Per ogni vettore
$\mathbf{v}$ scelto in partenza, una passata all'indietro fornisce il prodotto
$\mathbf{v}^\top \mathbf{J}$, cioè una combinazione delle righe di
$\mathbf{J}$, e per avere tutta la Jacobiana servirebbero quindi $q$ passate.
[Con la loss, però, $q
= 1$, e ne basta una]{.pt-matita}, il cui costo è un piccolo multiplo di quello
della passata in avanti, qualunque sia il numero $p$ dei parametri.

Per contare il multiplo consideriamo uno strato lineare, che riceve
$\mathbf{X} \in \mathbb{R}^{B \times d}$ ($B$ esempi di $d$ numeri ciascuno) e
restituisce $\mathbf{X}\mathbf{W}^\top$, con
$\mathbf{W} \in \mathbb{R}^{u \times d}$. La passata in avanti costa $2Bdu$
operazioni in virgola mobile, mentre quella all'indietro richiede due prodotti
dello stesso costo: il gradiente rispetto ai pesi, $\mathbf{G}^\top\mathbf{X}$,
e il gradiente rispetto all'ingresso, $\mathbf{G}\mathbf{W}$, dove
$\mathbf{G} \in \mathbb{R}^{B \times u}$ è il gradiente che arriva da valle. Ne
segue che il ritorno costa circa il doppio dell'andata, e un passo di
addestramento circa il triplo della sola passata in avanti.

La modalità diretta esegue il calcolo simmetrico: a ogni passata calcola un
prodotto $\mathbf{J}\mathbf{u}$ (un *Jacobian-vector product*,
`torch.func.jvp`), e per il gradiente richiederebbe quindi $p$ passate, una per
parametro. Le differenze finite, che spostano un parametro alla volta e
ripetono il calcolo, ne richiederebbero $p + 1$, e per giunta fornirebbero
soltanto una stima.

Con la loss il vettore di partenza è $\partial \mathcal{L}/\partial \mathcal{L}
= 1$, e `backward()` lo fornisce automaticamente. Su un tensore $\mathbf{y}$ non
scalare, invece, la chiamata fallisce («*grad can be implicitly created only
for scalar outputs*») se il vettore non le viene passato esplicitamente:
`y.backward(gradient=v)` calcola
$\mathbf{v}^\top\, \partial \mathbf{y}/\partial \mathbf{x}$.

Il secondo aspetto messo in luce dalla forma vettoriale è la sommatoria: un
parametro che alimenta più rami riceve un contributo per ciascun ramo, e i
contributi si sommano all'interno della stessa `backward()`, prima di arrivare
in `.grad`. È in questo punto che il grafo smette di essere una catena.

L'accumulo fra chiamate diverse è un fenomeno distinto, che dipende da una
scelta di progetto: `.grad` si aggiorna con `+=` e non con `=`. Di conseguenza
due `backward()` successive, anche su passate in avanti diverse, danno per
linearità il gradiente della somma delle due loss. Questo permette di
accumulare gradienti su più passate, ma obbliga il training loop ad azzerarli a
ogni passo. Ripetere la *stessa* chiamata sullo stesso grafo,
invece, solleva un errore quando il grafo ha salvato valori per il ritorno, cioè
quasi sempre (con `y = x + 1` non ne salva nessuno, e la seconda `backward()`
somma in silenzio).

```python
x = torch.tensor(3.0, requires_grad=True)
for _ in range(2):
    y = x**2 + 2*x          # un forward nuovo a ogni iterazione
    y.backward()
    print(x.grad)           # si somma: prima 8, poi 16
try:
    y.backward()            # di nuovo sullo stesso grafo
except RuntimeError as e:
    print(type(e).__name__)
```

```text
tensor(8.)
tensor(16.)
RuntimeError
```

La causa dell'errore rivela che cosa fa `backward()`: mentre percorre il grafo,
libera i valori intermedi salvati durante l'andata, quelli della
{numref}`fig-nastro-autograd`. Il grafo resta, ma i valori salvati per
percorrerlo vengono eliminati. Per conservarli si passa `retain_graph=True`, che
serve ogni volta che da una sola passata in avanti partono due passate
all'indietro: ad esempio quando due loss dipendono da un tronco comune, o quando
il generatore di una GAN alimenta due obiettivi. Poiché l'opzione richiede
memoria, non si usa per abitudine.

Il gradiente si deposita soltanto sulle **foglie** (*leaf*) del grafo, i
tensori creati direttamente con `requires_grad=True`, e i parametri di un
modello sono tutti foglie. Su un tensore intermedio, cioè prodotto da
un'operazione, `.grad` resta `None` e PyTorch emette un avviso; per leggere il
gradiente in un punto intermedio si chiama `y.retain_grad()` prima della
passata all'indietro.

Il blocco `with torch.no_grad():` sospende la registrazione delle operazioni,
ed è indispensabile durante la valutazione, quando i gradienti non servono e il
grafo occuperebbe memoria inutilmente. Il metodo `t.detach()` restituisce una
vista del tensore staccata dal grafo.

Le operazioni in-place sui tensori tracciati vanno evitate perché possono
invalidare i valori salvati per la passata all'indietro. PyTorch se ne accorge
grazie al contatore di versione (*version counter*) associato a ogni tensore: se
un valore salvato è stato modificato dopo il salvataggio, la `backward()`
solleva un errore invece di restituire un gradiente sbagliato.

Non tutte le operazioni propagano il gradiente. `t.item()` restituisce un
numero Python, e in quel punto il grafo si interrompe; `argmax`, gli indici e i
confronti producono tensori interi o booleani, privi di gradiente; `torch.round`
e `torch.floor` hanno derivata nulla quasi ovunque, e PyTorch restituisce $0$.
Se una di queste operazioni si trova all'interno di una rete, i parametri a
monte non ricevono alcun segnale; per questo l'operazione si sostituisce con
un'approssimazione liscia (ad esempio la softmax al posto dell’`argmax`) o con
uno stimatore apposito, come lo *straight-through estimator*.

Le derivate di ordine superiore si ottengono costruendo il grafo anche per il
calcolo del gradiente. In particolare, `torch.autograd.grad` con
`create_graph=True` restituisce una derivata che si può derivare di nuovo,
mentre `torch.func.grad` e `torch.func.hessian` offrono la stessa possibilità
con una sintassi funzionale.

```python
x = torch.tensor(3.0, requires_grad=True)
y = x**3
g, = torch.autograd.grad(y, x, create_graph=True)   # 3x² = 27, nel grafo
g2, = torch.autograd.grad(g, x)                      # 6x = 18
print(g.item(), g2.item())
```

```text
27.0 18.0
```

I valori salvati per il ritorno sono il costo in memoria della modalità
inversa, e con reti profonde e batch grandi occupano più memoria dei pesi (il
calcolo è nella {doc}`sezione sulla
backpropagation </RetiNeurali/backpropagation>`). La scelta opposta, che
risparmia memoria a spese del calcolo, è il *gradient checkpointing*:
`torch.utils.checkpoint.checkpoint(blocco, x, use_reentrant=False)` non
conserva le attivazioni interne del blocco e le ricalcola durante il ritorno,
con una passata in avanti in più per quel blocco. L'argomento `use_reentrant`
va scritto esplicitamente, perché la libreria emette un avviso finché non lo si
passa; il valore consigliato è `False`.

`````

Resta il caso in cui autograd non serve, che è anche il più comune: il modello
ha finito di imparare e viene soltanto usato. Riceve una foto e risponde, e
nessuno intende correggerne i pesi.

In questo caso i valori intermedi conservati per il ritorno occupano memoria
inutilmente, e con `torch.no_grad()` si può chiedere in anticipo di non
conservarli. Il comando racchiude la parte di codice in cui i pesi non vanno
corretti, e lì impedisce al grafo di formarsi. `no_grad()`
evita che la memoria si riempia, ma non libera quella già occupata. Lo useremo
a ogni valutazione, e la sezione sul {doc}`training loop <addestramento>` ne
mostra anche la variante più restrittiva, `torch.inference_mode()`.

Su tensori e autograd si regge tutto il resto di PyTorch, e la sezione sui
{doc}`moduli <moduli>` non fa altro che combinarli.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un tensore è un contenitore di numeri con un certo numero di assi: un numero
  solo, una fila, una tabella, una pila di tabelle. Il numero di assi si chiama
  rank (in PyTorch si legge con `ndim`), e le lunghezze lungo gli assi formano
  la shape. Una foto a colori è una pila di tre tabelle, una per colore.
- Ogni operazione viene eseguita subito e restituisce il suo risultato, e le
  regole sono quelle di {doc}`NumPy </Python/numpy>`: per sommare un numero a
  tutta una fila basta scrivere la somma una volta sola.
- Ogni tensore si trova su un dispositivo, la CPU o la scheda grafica: i
  calcoli avvengono dove stanno i numeri, e il codice resta lo stesso a patto
  che i tensori usati nella stessa operazione stiano sullo stesso dispositivo.
  Ciò che cambia è soprattutto la velocità.
- Autograd è il registratore: `requires_grad=True` lo accende su un tensore, e
  `.backward()` riavvolge il nastro e deposita la derivata, senza che nessuno ne
  scriva la formula a mano.
- Il gradiente depositato si somma a quello già presente, quindi va azzerato
  prima di ogni passo; il nastro, invece, si consuma mentre lo si riavvolge, e
  lo stesso nastro non si può riavvolgere due volte, a meno di chiedere in
  anticipo che gli appunti restino.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un tensore generalizza scalari, vettori e matrici a un numero qualunque
  di assi: lo descrivono il rank (numero di assi, `ndim`, da non confondere
  con il rango di una matrice) e la shape (forma). In PyTorch le immagini sono
  *channels-first*: $(B, C, H, W)$.
- L'esecuzione è immediata e le regole (broadcasting compreso) sono quelle di
  NumPy, con cui i tensori sulla CPU condividono la memoria (`from_numpy`,
  `numpy()`; `torch.tensor` invece copia).
- Ogni tensore si trova su un device (`"cpu"`, `"cuda"`, `"mps"`): i calcoli
  avvengono dove stanno i numeri, e il codice non cambia purché i tensori che
  si incontrano stiano sullo stesso device; fra CPU e GPU i numeri possono
  differire nelle ultime cifre.
- Autograd calcola i gradienti automaticamente: con `requires_grad=True` le
  operazioni vengono registrate nel grafo, e `.backward()` lo percorre a
  ritroso. È la backpropagation, cioè la regola della catena applicata a ritroso
  sul grafo computazionale, e costa un piccolo multiplo della passata in avanti.
- `.grad` si accumula a ogni `backward()` (da qui `zero_grad()`), si deposita
  solo sulle foglie, e la prima `backward()` libera i valori salvati (salvo
  `retain_graph=True`); `torch.no_grad()` evita di costruire il grafo quando i
  gradienti non servono.
- `t.view(...)` restituisce soltanto viste, e riesce solo se la nuova forma è
  compatibile con gli stride, condizione che vale non soltanto sui tensori
  contigui; `reshape` copia quando non può fare altrimenti.
```
`````
