---
titolo_ricerca: "Reti di Hopfield: la memoria associativa"
descrizione: "Come funziona una rete di Hopfield: una memoria che richiama un
  ricordo da un indizio parziale e si ripara da sola, con un esempio in poche
  righe."
---
# La memoria associativa di Hopfield

La memoria di un computer è organizzata per indirizzo: ogni dato occupa una
casella numerata, e per recuperarlo bisogna conoscere il numero esatto della
casella. Se sbagli anche una sola cifra, ottieni un dato qualsiasi. La memoria
umana funziona invece per contenuto. Bastano tre note stonate, fischiettate da
un passante, per farti tornare in mente l'intera canzone; basta un profumo per
restituirti una cucina di trent'anni fa, e mezza faccia intravista da un
autobus per farti ricordare il nome e il cognome di una persona. In questi casi
non forniamo un indirizzo ma un *frammento*, e il ricordo si completa da solo.
Una memoria che funziona in questo modo si chiama **memoria associativa**
(*associative memory*).

Nel 1982 John Hopfield mostra come costruire una memoria associativa con
neuroni artificiali {cite}`hopfield1982neural`. Hopfield era un fisico della
materia condensata, la branca della fisica che studia il comportamento dei
solidi e dei liquidi. In seguito era passato allo studio dei sistemi biologici,
e dal 1980 insegnava al California Institute of Technology.

Hopfield non parte da zero. Memorie interrogabili per contenuto esistevano già
da un decennio: le avevano proposte nel 1972, ciascuno indipendentemente dagli
altri, Teuvo Kohonen {cite}`kohonen1972correlation`, Kaoru Nakano
{cite}`nakano1972associatron`, James Anderson {cite}`anderson1972simple` e
Shun-ichi Amari {cite}`amari1972learning`.[^little] Queste memorie si
costruivano rafforzando il legame fra gli elementi che nei ricordi memorizzati
vanno d'accordo. Hopfield vi aggiunge l’energia, e con essa la ricerca sul tema
riprende slancio. L’energia è un unico numero associato a ogni configurazione
della rete, e Hopfield dimostra che la regola con cui i neuroni cambiano stato,
uno alla volta, non la fa mai aumentare. Da quel momento [i ricordi sono minimi
dell’energia, e ricordare è una discesa]{.pt-matita}.

Il modello di Hopfield è costruito come lo costruirebbe un fisico. Si
considerano $N$ neuroni che possono trovarsi soltanto in due stati, «acceso» o
«spento», come una fila di interruttori, e per questo si dicono binari. Lo stato
del neurone $i$ si scrive $s_i = +1$ se il neurone è acceso e $s_i = -1$ se è
spento. I neuroni sono collegati a due a due da pesi $w_{ij}$, numeri che
misurano quanto due neuroni tendono a concordare: un peso positivo indica che
i due neuroni preferiscono trovarsi nello stesso stato, un peso negativo che
preferiscono stati opposti. I pesi sono **simmetrici**, $w_{ij} = w_{ji}$, cioè
il legame fra due neuroni ha lo stesso valore nei due versi.

Un sistema di questo tipo ha la stessa struttura matematica del modello di
Ising, un modello di materiale magnetico, nella versione in cui i legami
possono avere segno qualunque. Nel modello di Ising ogni atomo si comporta come
una piccola freccia, che punta in su o in giù e risente dell'influenza delle
altre frecce.

Dall'immagine della freccia viene un'altra parola presa in prestito dalla
fisica, lo **spin**, che si incontra in tutti i lavori di fisica su queste reti.
Qui non serve sapere che cosa sia uno spin in fisica: basta l'immagine di una
freccia con due sole posizioni, che corrisponde a un neurone acceso o spento.
Le parole «stato» e «configurazione» sono sinonimi, e indicano entrambe
l'elenco $\mathbf{s}$ dei valori di tutti i neuroni in un dato momento.

La fisica statistica studia da decenni sistemi di questo tipo, e li affronta a
partire da due domande: qual è l'energia di ciascuna configurazione, e verso
quali configurazioni scende il sistema?

```{figure} ../figures/energia-paesaggio.svg
:name: fig-energia-paesaggio
:alt: Paesaggio di energia con tre valli i cui minimi, segnati in teal, sono i ricordi memorizzati; una pallina ocra etichettata «ricordo parziale / rumoroso» parte da un punto alto e una freccia terracotta la accompagna nel fondo della valle più vicina. L'asse verticale è l'energia E, quello orizzontale lo stato della rete.
:width: 92%

Il paesaggio di energia di una rete di Hopfield. Nel disegno i «pattern
memorizzati» sono i ricordi (sono tre, chiamati A, B e C), e i «minimi» sono i
fondovalle in cui si trovano. Sull'asse orizzontale («stato della rete») sono
disposte in successione tutte le configurazioni possibili. Lo stato «rumoroso»
da cui parte la pallina è l'indizio rovinato che diamo alla rete, e un
«aggiornamento» è il passo in cui un neurone guarda lo stato degli altri e
decide se cambiare.
```

La {numref}`fig-energia-paesaggio` riassume in un solo disegno l'intera idea. I
ricordi sono le valli del paesaggio, e la regola con cui la rete si aggiorna,
che non fa mai aumentare l'energia, li richiama da sola, senza bisogno di altri
interventi.

Nella figura la pallina non è un oggetto in più che si muove sopra il
paesaggio: la pallina *è* la rete, o più esattamente il suo stato, cioè quali
neuroni sono accesi in quel momento, segnato come un punto su una carta.

`````{tab} Elementare

Ogni ricordo memorizzato dalla rete scava una valle nel paesaggio della figura.
Lo stato della rete in un dato momento è una pallina appoggiata in un punto di
quel profilo. Dare alla rete un indizio, cioè un ricordo parziale o rovinato,
significa posare la pallina in alto sul pendio, vicino a una valle ma non sul
fondo. Da quel momento non c'è altro da fare: la pallina rotola e può soltanto
scendere, finché non si ferma nel punto più basso dei dintorni. Se l'indizio
somigliava al ricordo B più che agli altri, il fondo più vicino è proprio
quello della valle di B, e arrivarci *è* ricordare, con tutti i dettagli che
l'indizio non conteneva.

La melodia stonata del passante, ad esempio, ti posa sul fianco della valle
della canzone giusta, e la discesa fa il resto: non devi *cercare* il ricordo,
perché ci *cadi dentro*.

Restano due avvertenze, una sulla valle sbagliata e una sulla capienza. La
prima è che la pallina scende nella valle più *vicina*, che non è
necessariamente quella *giusta*. «Vicina», qui, vuol dire somigliante: due
configurazioni sono vicine quando differiscono per pochi neuroni. Se l'indizio
è troppo rovinato, somiglia più a un altro ricordo che a quello giusto, e la
pallina scende nella valle sbagliata con la stessa naturalezza con cui
scenderebbe in quella giusta.

La seconda avvertenza riguarda la **capienza** del paesaggio, cioè quanti
ricordi può contenere. Se si scavano troppe valli in poco spazio, i loro fianchi
si fondono e compaiono conche che nessuno ha mai memorizzato: sono miscele di
più ricordi, i **ricordi fantasma**. Le prime valli a fondersi sono quelle dei
ricordi che si somigliano, perché due ricordi simili scavano le loro valli una
accanto all'altra.

Per vedere quanto conta la capienza si può mettere alla prova diecimila volte
una rete di venticinque neuroni. Con tre ricordi presi a caso il richiamo
riesce l’88% delle volte, con quattro il 72%, con cinque il 54% e con sei il
36%. In una rete così piccola il peggioramento è graduale.

Nelle reti grandi, al contrario, il passaggio è netto, e almeno per ricordi
presi a caso si sa dove si trova la soglia: intorno al 14% del numero di
neuroni, cioè un ricordo ogni sette neuroni. Sotto quella quota la rete
funziona quasi sempre, al più con qualche neurone sbagliato su cento; appena
sopra smette quasi del tutto di funzionare.

Contro l'intuizione, a cedere di colpo è la rete grande e non quella piccola.
La ragione è la stessa che vale per i lanci di una moneta: dieci lanci possono
dare sette teste, mentre diecimila lanci danno teste in circa metà dei casi. In
una rete piccola ogni gruppo di ricordi estratto a caso fa storia a sé: in
alcuni gruppi i ricordi si disturbano poco, in altri molto, e la rete cede ogni
volta a una quota diversa. Se si guardano tutte le prove insieme si vede perciò
una discesa graduale. In una rete grande, invece, i disturbi di migliaia di
neuroni si compensano fra loro, ogni gruppo di ricordi si comporta come gli
altri e la rete cede sempre alla stessa quota: la discesa diventa uno scalino.

`````

`````{tab} Superiore

Consideriamo una rete di $N$ neuroni binari $s_i \in \{-1, +1\}$, raccolti in un
vettore, collegati da pesi simmetrici ($w_{ij} = w_{ji}$) e privi di
auto-connessioni ($w_{ii} = 0$). A ogni stato $\mathbf{s}$ si associa l'energia

$$
E(\mathbf{s}) = -\frac{1}{2}\, \mathbf{s}^\top \mathbf{W} \mathbf{s} = -\frac{1}{2} \sum_{i \neq j} w_{ij}\, s_i s_j,
$$

dove $\mathbf{W}$ è la matrice dei pesi e la somma percorre le coppie ordinate.
In questa somma ogni coppia di neuroni compare due volte, una per verso, e il
fattore $\tfrac12$ davanti alla somma compensa questo doppio conteggio. In
particolare, una coppia collegata da un peso positivo abbassa l'energia quando
i due neuroni concordano e la alza quando discordano; per i pesi negativi vale
l'opposto. Rispetto al modello generale manca il termine di soglia $+\sum_i b_i
s_i$: qui le soglie sono nulle, come nel codice.

La dinamica della rete è l’**aggiornamento asincrono** (*asynchronous update*):
si sceglie un neurone $i$, se ne calcola il **campo locale** (*local field*)
$h_i = \sum_j w_{ij} s_j$ e si pone $s_i \leftarrow \operatorname{sign}(h_i)$,
lasciando invariati tutti gli altri neuroni. In caso di parità si adotta la
convenzione $\operatorname{sign}(0) = s_i$, cioè il neurone resta com'è: è
quello che fa il codice, e senza questa convenzione lo stato uscirebbe da
$\{-1,+1\}$.

Che l'energia non possa aumentare si dimostra in tre passaggi, e ciascuno si
appoggia su ipotesi diverse. Nel primo si isolano i termini che contengono
$s_i$. Sono due somme, $-\tfrac12\sum_{l \neq i} w_{il}s_i s_l$ e
$-\tfrac12\sum_{k \neq i} w_{ki} s_k s_i$, che per la simmetria dei pesi sono
uguali e si raccolgono in $-s_i h_i$; inoltre $h_i$ non dipende da $s_i$,
perché $w_{ii} = 0$. Ne segue $E = -s_i h_i + \text{cost}$, dove la costante
non coinvolge $s_i$. Nel secondo si usa l'asincronia: se il neurone si
capovolge ($s_i \to -s_i$) mentre gli altri restano fermi, $h_i$ e la costante
non cambiano, e l'energia varia di $\Delta E = 2\, s_i h_i$. Nel terzo si usa
il fatto che il capovolgimento avviene solo quando
$\operatorname{sign}(h_i) \neq s_i$, cioè quando $s_i h_i = -|h_i|$, da cui

$$
\Delta E = -2\,|h_i| \le 0 .
$$

Ogni aggiornamento, dunque, fa diminuire l'energia o la lascia invariata.
L'energia resta invariata quando il neurone non cambia
stato, anche in caso di parità ($h_i = 0$), e diminuisce di $2|h_i|$ quando il
neurone si capovolge.

Senza la simmetria la dimostrazione non regge: le due somme non si raccolgono
più in $-s_i h_i$, un capovolgimento può far aumentare $E$, e la rete può
percorrere un ciclo senza fermarsi mai. Si consideri, ad esempio, una rete di
due neuroni con $w_{12} = 1$ e $w_{21} = -1$: il primo neurone tende ad
assumere lo stato del secondo, mentre il secondo tende ad assumere lo stato
opposto a quello del primo. Gli stati possibili sono quattro, e la rete li
percorre ciclicamente, uno dopo l'altro.

La discesa termina perché l'energia è limitata,
$|E| \le \tfrac12 \sum_{i \neq j} |w_{ij}|$, e ogni capovolgimento la abbassa
di almeno $2 \min\{|h_i| : h_i \neq 0\}$. Questo minimo è preso su un numero
finito di stati, ed è quindi positivo; ne segue che i capovolgimenti sono in
numero finito. Una passata completa senza capovolgimenti, in qualunque ordine,
certifica che la rete ha raggiunto un punto fisso, purché la passata visiti
ogni neurone; il codice lo garantisce estraendo a ogni passata una nuova
permutazione di tutti i neuroni.

La condizione $w_{ii} = 0$ si può indebolire in $w_{ii} \ge 0$. Con un termine
diagonale positivo, infatti, il neurone si capovolge solo se
$s_i \sum_{j \neq i} w_{ij} s_j < -w_{ii}$, e la discesa resta garantita; con
$w_{ii} < 0$ la garanzia cade.

All'ipotesi di asincronia, invece, non si può rinunciare. Con l'aggiornamento
sincrono, in cui tutti i neuroni si aggiornano nello stesso istante, e con
$\mathbf{W}$ simmetrica, la dinamica termina in un punto fisso oppure in un
ciclo di due stati che si alternano per sempre {cite}`goles1980periodic`.

I minimi dell'energia, cioè le valli del paesaggio, si costruiscono con la
**regola di Hebb** {cite}`hebb1949organization`. Per memorizzare i pattern
$\boldsymbol{\xi}^1, \dots, \boldsymbol{\xi}^M$, ciascuno dei quali è un
vettore di componenti $\pm 1$, i pesi si definiscono così:

$$
w_{ij} = \frac{1}{N} \sum_{\mu=1}^{M} \xi_i^{\mu}\, \xi_j^{\mu}
\qquad (i \neq j),
$$

dove $\xi_i^{\mu}$ è l’$i$-esimo bit del pattern $\mu$. In questo modo ogni
pattern rafforza i legami fra i propri bit concordi.

Sostituendo questi pesi nell'espressione dell'energia si ottiene la forma da
cui parte la versione moderna di queste reti, descritta nei
{doc}`paesaggi di oggi </ModelliEnergia/paesaggi-di-oggi>`:

$$
E(\mathbf{s}) = -\frac{1}{2N} \sum_{\mu=1}^{M}
\big(\boldsymbol{\xi}^{\mu} \cdot \mathbf{s}\big)^2 + \frac{M}{2},
$$

cioè ogni ricordo abbassa l'energia in proporzione al quadrato della propria
sovrapposizione con lo stato. Il termine $M/2$ è una costante, e corrisponde ai
contributi diagonali che la condizione $w_{ii} = 0$ toglie dalla somma. Per
stabilire se la regola renda $\boldsymbol{\xi}^\mu$ un minimo locale di $E$ si
calcola il campo locale sul pattern stesso. Se la rete si trova nello stato
$\boldsymbol{\xi}^\mu$, il campo locale sul neurone $i$ vale

$$
h_i^\mu = \underbrace{\frac{N-1}{N}\, \xi_i^{\mu}}_{\text{segnale}}
\;+\; \underbrace{\frac{1}{N} \sum_{\nu \neq \mu} \xi_i^{\nu}
\sum_{j \neq i} \xi_j^{\nu} \xi_j^{\mu}}_{\text{interferenza}} ,
$$

perché $(\xi_j^\mu)^2 = 1$ per ogni $j$. Il primo termine, il segnale, spinge
il neurone esattamente nello stato che il pattern prescrive. Il secondo è la
somma delle sovrapposizioni con tutti gli altri ricordi e agisce come un
disturbo: il bit resta al suo posto finché questo disturbo, moltiplicato per
$\xi_i^\mu$, non scende sotto $-(N-1)/N$. Dalla stessa espressione discendono
tre conseguenze. I pattern quasi ortogonali, per i quali l'interferenza è
piccola, sono stabili; aggiungere troppi pattern fa crescere il disturbo finché
non prevale; infine, a pesare non è soltanto il numero dei pattern, ma anche
quanto si somigliano, come si vedrà con la T, la L e la X.

Per pattern casuali si ottengono stime quantitative. L'interferenza è una somma
di $(M-1)(N-1)$ termini $\pm 1/N$ indipendenti, con media nulla e varianza
$\approx M/N$. Per il teorema del limite centrale, quindi, un bit è instabile
al primo passo con probabilità $\approx \Phi\big(-\sqrt{N/M}\big)$, dove
$\Phi$ è la funzione di ripartizione della normale standard; per
$M/N = 0{,}138$ questa probabilità vale $0{,}0036$. Se invece si richiede che
tutti i bit di tutti i pattern restino fermi con probabilità che tende a uno,
serve $M < N/(4 \ln N)$ {cite}`mceliece1987capacity`: il limite vale $1{,}9$
ricordi per $N = 25$ e $271$ per $N = 10\,000$, dove $0{,}138\,N$ ne darebbe
$1380$. La differenza fra le due capienze sta nella tolleranza: la più grande
ammette che una piccola frazione di bit resti sbagliata, la più piccola no.

L'analisi di meccanica statistica di Daniel Amit, Hanoch Gutfreund e Haim
Sompolinsky {cite}`amit1985storing`, condotta con i metodi dei vetri di spin,
mostra che la memoria associativa esiste solo per $M < \alpha_c N$, con
$\alpha_c = 0{,}138$. Oltre quella soglia il recupero non
si degrada gradualmente, ma crolla tutto insieme: la transizione è del primo
ordine.

Il valore $0{,}14$, che si trova citato dappertutto, non viene da scoperte
successive: è un arrotondamento, e compare nello stesso articolo del 1985, che
scrive $0{,}138$ sotto la formula e nei due grafici e circa $0{,}14$ nel
sommario e nella conclusione. Il valore $0{,}138$ è quello della soluzione a
simmetria di replica; rompendo la simmetria a un passo, gli stati di richiamo
sopravvivono fino a $\alpha \approx 0{,}144$ {cite}`crisanti1986saturation`.
Anche sotto la soglia, inoltre, il richiamo non è perfetto: vicino ad
$\alpha_c$ il ricordo richiamato contiene ancora una frazione di bit sbagliati
dell'ordine dell'uno o due per cento, e per questo i teoremi parlano di ricordi
«quasi» perfetti.

Le ipotesi sono essenziali, perché sono ciò che rende quel numero un teorema e
non un'osservazione: pattern casuali e non correlati, rete completamente
connessa, limite termodinamico $N \to \infty$ a carico $M/N$ fisso, temperatura
nulla, simmetria di replica e tolleranza per una piccola frazione di bit errati
nel richiamo. Al di fuori di queste ipotesi il numero va usato con cautela, e
la rete di venticinque neuroni ne dà un esempio: per $N = 25$ non c'è alcun
limite termodinamico, e la transizione è del tutto sfumata.

Con pattern casuali il richiamo perfetto riesce con frequenza $0{,}88$ per
$M = 3$, $0{,}72$ per $M = 4$, $0{,}54$ per $M = 5$ e ancora $0{,}36$ per
$M = 6$, un numero di pattern quasi doppio del valore $M \approx 3{,}5$ in
cui la formula asintotica collocherebbe il crollo ($0{,}138 \times 25$). Non si
osserva nessun crollo, ma una discesa regolare. Quel prodotto fornisce soltanto
un ordine di grandezza, perché il crollo è un fenomeno delle reti grandi, e
usarlo come soglia per venticinque neuroni è un errore. Le frequenze
vengono da diecimila prove per punto, con gli $M$ pattern estratti di nuovo a
ogni prova e sei bit invertiti su venticinque.

Si noti che il limite dipende dalla regola di Hebb, e non dalla rete in sé. Con
la regola della pseudo-inversa,
$\mathbf{W} = \boldsymbol{\Xi}^{+}\boldsymbol{\Xi}$, dove i ricordi sono le
righe di $\boldsymbol{\Xi} \in \mathbb{R}^{M \times N}$, la matrice dei pesi è
la proiezione sul sottospazio generato dai ricordi. In questo caso ogni insieme
di ricordi linearmente indipendenti, anche correlati fra loro, è stabile e
privo di errori per ogni $M < N$
{cite}`personnaz1985information,kanter1987associative`. Il peso $w_{ij}$,
però, non dipende più soltanto dai neuroni $i$ e $j$, e la regola smette di
essere locale.

Quanto al costo computazionale, un aggiornamento richiede $O(N)$ operazioni e
una passata $O(N^2)$. La regola di Hebb conserva circa $0{,}138\,N$ ricordi da
$N$ bit in $N(N-1)/2$ pesi, cioè poco più di un quarto di bit per peso.

Anche sotto la soglia il paesaggio contiene minimi non richiesti. Ci sono
anzitutto gli opposti $-\boldsymbol{\xi}^{\mu}$ dei pattern, profondi
quanto i pattern stessi perché $E(-\mathbf{s}) = E(\mathbf{s})$; e ci sono le
**miscele spurie**. Con tre pattern le miscele sono le $2^3$ combinazioni
$\operatorname{sign}(\pm\boldsymbol{\xi}^{1} \pm \boldsymbol{\xi}^{2} \pm
\boldsymbol{\xi}^{3})$, cioè voti a maggioranza fra i tre pattern, ciascuno
preso con il segno scelto. Per pattern casuali la maggioranza di tre concorda
con ciascuno di essi con probabilità $3/4$, e quindi ogni miscela ha
sovrapposizione $1/2$ con ciascuno dei tre pattern da cui nasce, preso con il
suo segno. Con la T, la L e la X tutte e otto le miscele sono punti fissi e,
con i gemelli capovolti delle lettere, sono i soli minimi spuri in cui la rete
si ferma.

`````

## Una memoria che si ripara da sola, in poche righe

Il codice costruisce una rete di venticinque neuroni, disposti in una griglia
di cinque per cinque caselle, e le fa memorizzare tre lettere stilizzate: una
T, una L e una X. La memorizzazione occupa due righe: a ogni coppia di caselle
il codice assegna un legame, tanto più forte quanto più spesso le due caselle,
nelle tre lettere, vanno d'accordo. È la regola che scava le valli, e si chiama
regola di Hebb dal nome del neuropsicologo Donald Hebb, che nel 1949 propose
per le sinapsi del cervello questo principio: due cellule che si attivano
insieme rafforzano il legame che le unisce {cite}`hebb1949organization`.

Poi il codice rovina ciascuna lettera invertendo sei caselle scelte a caso (sei
su venticinque, il 24%) e lascia che la rete si corregga da sola, una casella
alla volta, finché nessuna cambia più.

Il valore di ciascun legame si può calcolare a mano. Prendiamo, ad esempio, la
seconda e la terza casella della prima riga: nella T sono entrambe accese,
nella L e nella X sono entrambe spente. Le due caselle vanno d'accordo tre
volte su tre, e il loro legame vale $3/25 = 0{,}12$ (tre accordi, divisi per le
venticinque caselle), il massimo possibile con tre ricordi.

Prendiamo invece la prima e la seconda casella della stessa riga. Vanno
d'accordo solo nella T, dove sono accese entrambe, e sono in disaccordo nella L
e nella X. Un accordo e due disaccordi danno $1 - 1 - 1 = -1$. Il risultato si
divide per il numero di caselle, venticinque: in una griglia più grande ogni
casella ha più legami, e la divisione mantiene dello stesso ordine di grandezza
la spinta complessiva che riceve dalle altre. Si ottiene così $-0{,}04$: un
legame debole e di segno negativo, che tenderà a tenere diverse quelle due
caselle. Tutti i legami della rete sono numeri di questo tipo, e costituiscono
tutto ciò che la rete «sa».

Il codice costruisce i legami con questa regola, poi mette alla prova la rete.

```python
import numpy as np

rng = np.random.default_rng(42)

# Tre lettere stilizzate 5x5: '#' = pixel acceso (+1), '.' = spento (-1)
LETTERE = {
    "T": ["#####",
          "..#..",
          "..#..",
          "..#..",
          "..#.."],
    "L": ["#....",
          "#....",
          "#....",
          "#....",
          "#####"],
    "X": ["#...#",
          ".#.#.",
          "..#..",
          ".#.#.",
          "#...#"],
}

def a_vettore(disegno):
    """Da lista di stringhe a vettore di +1/-1."""
    return np.array([1 if c == "#" else -1
                     for riga in disegno for c in riga])

def a_righe(s):
    """Da vettore di +1/-1 a cinque stringhe stampabili."""
    griglia = np.where(s == 1, "#", ".").reshape(5, 5)
    return ["".join(riga) for riga in griglia]

pattern = np.array([a_vettore(d) for d in LETTERE.values()])   # forma (3, 25)
N = pattern.shape[1]

# Regola di Hebb: somma dei prodotti esterni, diagonale a zero
W = (pattern.T @ pattern) / N
np.fill_diagonal(W, 0.0)

def energia(s):
    """E(s) = -1/2 s^T W s (soglie nulle)."""
    return -0.5 * s @ W @ s

def richiama(s, W, max_passate=10):
    """Aggiornamento asincrono fino a un punto fisso (minimo locale)."""
    s = s.copy()
    for _ in range(max_passate):
        cambiato = False
        for i in rng.permutation(N):        # un neurone alla volta
            campo = W[i] @ s                # campo locale sul neurone i
            # in caso di parita' il neurone resta com'e'. Il confronto vuole una
            # tolleranza: i legami sono multipli di 1/25, che in virgola mobile
            # non sono esatti, e un campo nullo esce come 1e-17 invece che come 0
            nuovo = np.sign(campo) if abs(campo) > 1e-9 else s[i]
            if nuovo != s[i]:
                s[i] = nuovo
                cambiato = True
        if not cambiato:                    # nessun cambiamento: stato stabile
            break
    return s

def corrompi(s, quanti=6):
    """Inverte 'quanti' bit scelti a caso (6 su 25 = 24%)."""
    s = s.copy()
    indici = rng.choice(N, size=quanti, replace=False)
    s[indici] = -s[indici]
    return s

for nome, disegno in LETTERE.items():
    originale = a_vettore(disegno)
    rumoroso = corrompi(originale)          # 24% dei pixel invertiti
    recuperato = richiama(rumoroso, W)
    esito = ("recuperato" if np.array_equal(recuperato, originale)
             else "NON recuperato")
    print(f"{nome}:  E = {energia(rumoroso):+.2f} "
          f"-> {energia(recuperato):+.2f}  ({esito})")
    print("   corrotto   richiamato")
    for r1, r2 in zip(a_righe(rumoroso), a_righe(recuperato)):
        print(f"   {r1}      {r2}")
    print()
```

```text
T:  E = -2.08 -> -11.20  (recuperato)
   corrotto   richiamato
   #.###      #####
   ..#..      ..#..
   #.#.#      ..#..
   .##..      ..#..
   .###.      ..#..

L:  E = -3.68 -> -11.20  (recuperato)
   corrotto   richiamato
   #...#      #....
   ##..#      #....
   #.#..      #....
   ##...      #....
   ###.#      #####

X:  E = -3.04 -> -11.04  (recuperato)
   corrotto   richiamato
   #.#.#      #...#
   ##.##      .#.#.
   ...##      ..#..
   .#.#.      .#.#.
   #...#      #...#
```

Tutte e tre le lettere vengono ricostruite intatte a partire dalle loro versioni
rovinate. Per la T, ad esempio, l'energia scende da $-2{,}08$, il valore dello
stato corrotto, a $-11{,}20$, il valore della lettera richiamata.

Il programma ottiene questi due numeri sommando un contributo per ogni coppia
di caselle: una coppia il cui stato rispetta il legame che la unisce abbassa il
totale, una coppia che lo contraddice lo alza. Il fatto che i due valori siano
negativi non ha alcun significato particolare. Su una carta geografica le
altitudini hanno uno zero, il livello del mare; l'energia non ha uno zero di
questo tipo, e un suo valore, preso da solo, non dice nulla: acquista
significato solo se confrontato con un'altra energia dello stesso paesaggio.
Qui l'unico fatto che conta è che $-11{,}20$ sta più in basso di $-2{,}08$.

La stampa mostra lo stato iniziale e quello finale, ma nasconde la parte più
interessante: i passi intermedi. La {numref}`fig-hopfield-ricorda` li mostra
tutti, e mette accanto le due immagini che finora sono rimaste separate. A
sinistra c'è la griglia di venticinque caselle, in cui a ogni *aggiornamento*
cambia colore al più una casella; un aggiornamento è infatti il passo in cui
una casella guarda lo stato delle altre e decide se cambiare. A destra c'è la
pallina, cioè l'energia. Le due immagini mostrano la stessa cosa da due punti
di vista: ogni casella che cambia colore corrisponde a uno scalino che la
pallina scende.

Nella figura si vede la proprietà che fa della rete una memoria:
[l'energia non risale mai]{.pt-matita}. Scende quando una casella cambia stato,
e resta ferma quando la casella esamina le altre e decide di restare com'è. Il
disegno mostra soltanto i sei cambiamenti, perché sono gli unici passi in cui
succede qualcosa.

Che i cambiamenti siano sei, quante sono le caselle rovinate, è il caso più
favorevole e non una regola: in questa prova ogni casella sbagliata si è
corretta una volta sola, e nessuna casella giusta è cambiata per errore. Alla
fine nessun aggiornamento modifica più la griglia, e la rete si trova in un
**punto fisso** (*fixed point*).

```{figure} ../figures/hopfield-ricorda.svg
:name: fig-hopfield-ricorda
:alt: A sinistra una griglia di cinque per cinque neuroni: parte da una lettera T con sei pixel invertiti, e a ogni passo un solo neurone si capovolge finché la T è ricomposta. A destra l'energia della rete, che a ogni cambiamento scende a scatti e non risale mai: dal −2,08 dello stato corrotto al −11,20 del ricordo richiamato, in sei cambiamenti. Arrivata in fondo, la rete si ferma da sola.
:width: 92%

Sei cambiamenti, un neurone alla volta: la T corrotta si ricompone, e
l'energia scende a ogni passo senza mai risalire, finché nessun neurone cambia
più.
```

Il codice rispetta le tre ipotesi che garantiscono la discesa dell'energia. La
prima è che la diagonale di $\mathbf{W}$ sia nulla (`np.fill_diagonal`):
nessuna casella è collegata a se stessa, e la spinta che riceve mentre decide
non dipende dal suo stesso stato. La seconda è che $\mathbf{W}$ sia simmetrica,
e lo è perché è una somma di prodotti esterni: il legame fra due caselle ha lo
stesso valore nei due versi. Per questo la variazione che una casella valuta
quando decide è la stessa che subisce l'energia totale. La terza è che le
caselle si aggiornino una alla volta, in un ordine che `rng.permutation`
rimescola a ogni passata. Il ciclo si ferma quando una passata intera non
cambia niente, cioè in un punto fisso.

L'ipotesi che si dimentica più facilmente è l'aggiornamento di una casella
alla volta. Una casella cambia solo quando il suo stato è in disaccordo con la
spinta che riceve dalle altre, e se nel frattempo le altre restano ferme
l'energia può soltanto scendere. Se invece tutte le caselle si aggiornassero
insieme, ciascuna deciderebbe supponendo ferme le altre, e la rete potrebbe
oscillare per sempre fra due stati. È ciò che accade a due persone che, per
lasciarsi passare, si spostano entrambe dallo stesso lato, poi entrambe
dall'altro, e così via.

La stampa delle tre lettere viene da una prova sola. Il numero
$42$ è il seme del generatore di numeri pseudocasuali: fissa la sequenza delle
estrazioni, cioè le sei caselle rovinate e l'ordine in cui le caselle vengono
visitate, in modo che chi esegue il codice ottenga la stessa stampa. Con un
seme diverso cambiano le estrazioni, e con esse la stampa.

Per sapere quanto è affidabile la rete bisogna ripetere la prova molte volte, e
il codice lo fa in due modi. Il primo usa ricordi presi a caso, da tre a sei,
estratti di nuovo a ogni prova. Il secondo rovina diecimila volte ciascuna delle
tre lettere T, L e X, e conta dove la rete si ferma. Il codice misura poi quanto
le tre lettere si somigliano: per ogni coppia di lettere si contano le caselle
su cui concordano e si sottraggono quelle su cui discordano. Di questo saldo si
tiene il valore assoluto, perché un ricordo e il suo esatto opposto producono
lo stesso disturbo. Più il saldo è piccolo, meno le due lettere si somigliano;
su venticinque caselle, che sono in numero dispari, il saldo minimo è 1.

```python
from itertools import combinations, product
from math import comb

def prova(P, W, mu):
    """Rovina il ricordo mu in sei caselle e lo fa richiamare alla rete W."""
    return richiama(corrompi(P[mu]), W)

def fra(r, stati):
    """Lo stato r e' uno di quelli dell'elenco?"""
    return any(np.array_equal(r, x) for x in stati)

# ricordi presi a caso, ridisegnati a ogni prova: quante volte il richiamo
# restituisce il ricordo giusto, casella per casella
PROVE = 10_000
for M in (3, 4, 5, 6):
    riusciti = 0
    for _ in range(PROVE):
        P = rng.choice([-1, 1], size=(M, N))
        W_M = (P.T @ P) / N
        np.fill_diagonal(W_M, 0.0)
        mu = rng.integers(M)
        riusciti += np.array_equal(prova(P, W_M, mu), P[mu])
    print(f"{M} ricordi a caso: richiamo perfetto {riusciti / PROVE:.2f}")

# T, L e X rovinate diecimila volte ciascuna: dove si ferma la rete.
# Una miscela vota a maggioranza fra le tre lettere, ciascuna presa
# diritta o capovolta: le combinazioni di segno sono otto.
miscele = [np.sign(a * pattern[0] + b * pattern[1] + c * pattern[2])
           for a, b, c in product((1, -1), repeat=3)]
esiti = dict.fromkeys(["la lettera di partenza", "una miscela delle tre",
                       "un'altra lettera, capovolta", "un'altra lettera",
                       "la lettera di partenza, capovolta",
                       "nessuna di queste"], 0)
for mu in range(3):
    altre = [pattern[nu] for nu in range(3) if nu != mu]
    for _ in range(10_000):
        r = prova(pattern, W, mu)
        if np.array_equal(r, pattern[mu]):
            esiti["la lettera di partenza"] += 1
        elif fra(r, miscele):
            esiti["una miscela delle tre"] += 1
        elif fra(r, [-x for x in altre]):
            esiti["un'altra lettera, capovolta"] += 1
        elif fra(r, altre):
            esiti["un'altra lettera"] += 1
        elif np.array_equal(r, -pattern[mu]):
            esiti["la lettera di partenza, capovolta"] += 1
        else:
            esiti["nessuna di queste"] += 1
print()
for dove, quante in esiti.items():
    print(f"{dove:34s} {quante:6d} su 30000")
falliti = 30000 - esiti["la lettera di partenza"]
print(f"fallimenti {falliti}, finiti in una miscela "
      f"{esiti['una miscela delle tre'] / falliti:.0%}")
ferme = sum(np.array_equal(richiama(m, W), m) for m in miscele)
print(f"miscele da cui la rete non si muove: {ferme} su {len(miscele)}")

# quanto si somigliano: caselle concordi meno discordi, senza segno
print()
saldi = [abs(int(pattern[a] @ pattern[b]))
         for a, b in combinations(range(3), 2)]
print(f"saldo T-L {saldi[0]}, T-X {saldi[1]}, L-X {saldi[2]}: "
      f"in media {np.mean(saldi):.1f}")
# fra due disegni a caso il saldo vale |N - 2k| con probabilita' C(N,k)/2^N
atteso = sum(abs(N - 2 * k) * comb(N, k) for k in range(N + 1)) / 2**N
print(f"saldo atteso fra due disegni a caso: {atteso:.1f}")
```

```text
3 ricordi a caso: richiamo perfetto 0.88
4 ricordi a caso: richiamo perfetto 0.72
5 ricordi a caso: richiamo perfetto 0.54
6 ricordi a caso: richiamo perfetto 0.36

la lettera di partenza              27839 su 30000
una miscela delle tre                1882 su 30000
un'altra lettera, capovolta           167 su 30000
un'altra lettera                      112 su 30000
la lettera di partenza, capovolta       0 su 30000
nessuna di queste                       0 su 30000
fallimenti 2161, finiti in una miscela 87%
miscele da cui la rete non si muove: 8 su 8

saldo T-L 3, T-X 1, L-X 1: in media 1.7
saldo atteso fra due disegni a caso: 4.0
```

Con ricordi presi a caso il richiamo perfetto cala gradualmente, da 88 prove su
cento con tre ricordi a 36 con sei. Con la T, la L e la X il risultato è
migliore: il richiamo riesce 27839 volte su 30000, quasi il 93%, più dell’88%
ottenuto con tre ricordi presi a caso.

Nelle prove restanti la rete si ferma altrove, e quasi nove fallimenti su dieci
(l’87%) finiscono in una conca che nessuno ha memorizzato: una miscela delle
tre lettere. In una miscela ogni casella prende il colore che ha nella
maggioranza delle tre lettere, ciascuna presa diritta o con i colori
rovesciati. Le combinazioni di questo tipo sono otto, e sono tutte conche vere:
se la rete viene posta in una qualunque di esse, non si muove più. Il restante
decimo dei fallimenti si divide in due parti: la più grande finisce in un'altra
lettera capovolta, cioè con i colori scambiati, la più piccola in un'altra
lettera diritta.

Che compaiano lettere capovolte è inevitabile. Se si scambiano acceso e spento
in tutte le caselle, le coppie di caselle che andavano d'accordo continuano ad
andarci, e di conseguenza ogni ricordo ha un gemello capovolto, profondo
esattamente quanto lui. Il gemello della lettera *da cui si è partiti*, però,
in trentamila prove non compare neanche una volta, perché è troppo lontano. Lo
stato di partenza differisce dalla lettera in sei caselle su venticinque, e
quindi dalla sua immagine capovolta in diciannove. Il gemello ha
la stessa profondità, ma si trova dall'altra parte del paesaggio, e una discesa
che cambia una casella alla volta non lo raggiunge mai.

Questa rete si trova in condizioni più favorevoli di quelle che la teoria
presuppone. Le tre lettere, infatti, non sono state estratte a caso, ma scelte
in modo da somigliarsi il meno possibile, e il saldo lo conferma: vale 3 fra T e
L e 1 nelle altre due coppie, in media 1,7, mentre fra due disegni presi a caso
il valore atteso è 4,0.

La somiglianza fra i ricordi fa fondere i fianchi delle valli, e lettere scelte
per somigliarsi poco scavano valli più distanti fra loro. La capienza teorica,
d'altra parte, è calcolata su ricordi presi a caso e su reti grandi, mentre qui
i ricordi non sono casuali e la rete non è grande. La rete deve quindi quel 93%
alla forma di questo paesaggio più che al codice, e a decidere questa forma
siamo stati noi, quando abbiamo scelto le lettere.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una memoria associativa si interroga con un frammento, non con un
  indirizzo: bastano tre note fischiettate da un passante perché la canzone
  torni in mente intera.
- Nella rete di Hopfield ogni ricordo memorizzato è una valle scavata nel
  paesaggio. L'indizio stabilisce dove posare la pallina; la pallina rotola (può
  soltanto scendere), e il fondo in cui si ferma è il ricordo completo. La
  regola che scava le valli si limita a legare fra loro le caselle che nei
  ricordi vanno d'accordo.
- La capienza è limitata, e per le reti grandi e i ricordi presi a caso se ne
  conosce il valore: circa il 14% del numero di neuroni. Superata quella quota
  il richiamo non peggiora un poco alla volta, ma crolla tutto insieme.
- Su una rete piccola come quella dell'esempio il 14% non vale, e non c'è
  nessuna soglia netta: ripetendo la prova diecimila volte si osserva un
  peggioramento graduale (con tre ricordi presi a caso il richiamo riesce
  l’88% delle volte, con quattro il 72%, con cinque il 54%, con sei il 36%).
  Nel paesaggio compaiono anche conche che nessuno ha mai memorizzato, cioè
  miscele di più ricordi, e il gemello capovolto di ogni ricordo.
- La pallina finisce nella valle più *vicina*, che non è necessariamente
  quella giusta. Inoltre la rete sa soltanto ricordare: non inventa a comando
  (al più cade in un ricordo fantasma) e può soltanto scendere. Sono questi i
  due limiti che la {doc}`sezione sulle macchine di Boltzmann
  </ModelliEnergia/boltzmann>` affronta con la temperatura e i neuroni
  nascosti.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Una memoria associativa si interroga con un frammento, non con un
  indirizzo: il ricordo si completa da solo.
- Nella rete di Hopfield {cite}`hopfield1982neural` i ricordi sono minimi
  dell'energia $E(\mathbf{s}) = -\tfrac{1}{2}\, \mathbf{s}^\top \mathbf{W}
  \mathbf{s}$; la regola di Hebb costruisce le valli, e l'aggiornamento
  asincrono, che non fa mai aumentare $E$, completa i ricordi corrotti
  scendendo nel minimo più vicino.
- La capienza è di circa il 14% del numero di neuroni ($\alpha_c = 0{,}138$)
  {cite}`amit1985storing`, e oltre la soglia il richiamo non si degrada
  gradualmente, ma crolla. Si tratta però di un risultato asintotico, valido
  per pattern casuali e non correlati: su reti piccole la transizione è
  sfumata e la degradazione graduale. Il limite dipende dalla regola di Hebb:
  con la pseudo-inversa è stabile ogni insieme di $M < N$ ricordi linearmente
  indipendenti, al prezzo di una regola non locale. Il paesaggio contiene
  anche minimi spuri: i gemelli capovolti $-\boldsymbol{\xi}^\mu$ e le
  miscele dei ricordi.
- La rete *ricorda* ma non *inventa*, e può solo scendere: sono i due limiti
  che la {doc}`sezione sulle macchine di Boltzmann </ModelliEnergia/boltzmann>`
  affronta con la temperatura e i neuroni nascosti.
```
`````

[^little]: Nel 1974 William Little studia una rete in cui i neuroni si
    aggiornano tutti nello stesso istante, ciascuno con una probabilità che
    cresce con la spinta ricevuta, e mostra che può conservare a lungo una
    traccia di dov'è passata: non una configurazione in cui si ferma, ma una
    somiglianza fra configurazioni lontane nel tempo, che lui chiama *stato
    persistente* {cite}`little1974existence`.
